# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI service exposing Arena state and application events."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import ClassVar

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastmcp import FastMCP
from typing_extensions import override

from ...config import APIConfig, MetricDefinition
from ..eventbus import ApplicationService, AssistantEvent, EventBus
from ..experiments import (
    Experiment,
    ExperimentNotFoundError,
    ExperimentService,
    ExperimentServiceUnavailableError,
    ExperimentStatusDetail,
)
from ..experiments.conversation import MAX_CONVERSATION_CHARS, ConversationMessage
from ..experiments.operations import ExperimentOperations, experiment_flags
from ..experiments.service import EXPERIMENT_ID_METADATA_KEY
from ..subagents import (
    SubagentActivity,
    SubagentJob,
    SubagentPermissionError,
    SubagentService,
)
from .agent_listener import (
    JUDGE_MCP_PATH,
    AgentListener,
    AgentListenerAddress,
    build_agent_listener_app,
)
from .mcp import build_judge_http_app, build_judge_mcp_server, build_mcp_server
from .models import (
    ExperimentActivity,
    ExperimentMessageCreate,
    ExperimentMove,
    ExperimentMoveReceipt,
    ExperimentSummary,
    ServiceStatus,
    SubagentJobDetail,
    SubagentPermissionDecision,
    SubagentPermissionResolution,
)

_SSE_HEARTBEAT_SECONDS = 15.0
_STATIC_DIR = Path(__file__).with_name("static")
_LOGGER = logging.getLogger(__name__)
_MCP_PATH = "/mcp"
_JUDGE_MCP_PATH = JUDGE_MCP_PATH
_EXPERIMENT_NOT_FOUND = "Experiment not found."
_JOB_NOT_FOUND = "Subagent job not found."


class _EmbeddedUvicornServer(uvicorn.Server):
    """Run Uvicorn without taking ownership of application process signals."""

    @contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        """Leave SIGINT handling to the Inventory Agent process."""
        yield


class APIService(ApplicationService):
    """Serve the Dashboard, experiment queries, event stream, and both MCP endpoints.

    ``/mcp`` serves the manager tools. ``/mcp-judge/`` serves the judge tools
    only to requests that carry a live run's credential.
    """

    service_name: ClassVar[str] = "api"
    event_sub_topic_glob: ClassVar[str | None] = "*"

    def __init__(
        self,
        *,
        config: APIConfig,
        experiments: ExperimentService,
        subagents: SubagentService,
        event_bus: EventBus,
        agent_listener: AgentListenerAddress | None = None,
    ) -> None:
        super().__init__(event_bus=event_bus)
        self._config: APIConfig = config
        self._experiments: ExperimentService = experiments
        self._subagents: SubagentService = subagents
        self._event_queues: set[asyncio.Queue[AssistantEvent | None]] = set()
        self._server: uvicorn.Server | None = None
        self._server_task: asyncio.Task[None] | None = None
        self._mcp_server: FastMCP = build_mcp_server(experiments, subagents)
        self._judge_mcp_server: FastMCP = build_judge_mcp_server(experiments, subagents)
        # Only an explicit address adds the judge listener; the API itself keeps its own listener.
        self._agent_listener: AgentListener | None = None
        if agent_listener is not None:
            self._agent_listener = AgentListener(
                build_agent_listener_app(self._judge_mcp_server, self._subagents),
                host=agent_listener.host,
                port=agent_listener.port,
            )
        self.app: FastAPI = self._build_app()

    @classmethod
    @override
    def from_config(
        cls,
        config: APIConfig,
        *,
        experiments: ExperimentService,
        subagents: SubagentService,
        event_bus: EventBus,
        agent_listener: AgentListenerAddress | None = None,
    ) -> APIService:
        """Build the API service from validated configuration; ``agent_listener`` adds the judge listener."""
        return cls(
            config=config,
            experiments=experiments,
            subagents=subagents,
            event_bus=event_bus,
            agent_listener=agent_listener,
        )

    @override
    async def start_all(self) -> None:
        """Start the API service and wait until Uvicorn accepts requests."""
        server_config = uvicorn.Config(
            self.app,
            host=self._config.host,
            port=self._config.port,
            log_level="info",
            log_config=None,
        )
        self._server = _EmbeddedUvicornServer(server_config)
        self._server_task = asyncio.create_task(self._serve())
        try:
            while not self._server.started:
                if self._server_task.done():
                    await self._server_task
                await asyncio.sleep(0.01)
        except BaseException:
            _LOGGER.exception("API service failed to start on %s:%s.", self._config.host, self._config.port)
            self._server = None
            self._server_task = None
            raise
        _LOGGER.info("API service listening on %s:%s.", self._config.host, self._config.port)
        _LOGGER.info("FastMCP serving manager tools at %s and judge tools at %s/.", _MCP_PATH, _JUDGE_MCP_PATH)
        if self._agent_listener is not None:
            try:
                await self._agent_listener.start()
            except BaseException:
                await self.stop_all()
                raise

    async def _serve(self) -> None:
        """Run Uvicorn while translating its process-level startup failure."""
        assert self._server is not None
        try:
            await self._server.serve()
        except SystemExit as exc:
            raise RuntimeError(
                f"API server could not bind to {self._config.host}:{self._config.port}. "
                "The address may already be in use; stop the existing Inventory Agent "
                "or configure another port."
            ) from exc

    async def wait_until_stopped(self) -> None:
        """Wait for the running HTTP server to stop."""
        if self._server_task is None:
            raise RuntimeError("API service is not running.")
        await asyncio.shield(self._server_task)

    @override
    async def stop_all(self) -> None:
        """Stop the HTTP server and close active event streams."""
        for queue in tuple(self._event_queues):
            queue.put_nowait(None)
        if self._agent_listener is not None:
            await self._agent_listener.stop()
        if self._server is not None:
            self._server.should_exit = True
        if self._server_task is not None:
            await self._server_task
        self._server = None
        self._server_task = None
        self._event_queues.clear()

    @override
    async def handle_events(self, event: AssistantEvent) -> None:
        """Forward application events to every connected SSE subscriber."""
        for queue in tuple(self._event_queues):
            queue.put_nowait(event)

    def _summary(self, experiment: Experiment, jobs: list[SubagentJob]) -> ExperimentSummary:
        """Combine an experiment record with its live work, block, and approval state."""
        pending = {permission.run_id for permission in self._subagents.list_pending_permissions()}
        return ExperimentSummary.model_validate(experiment, from_attributes=True).model_copy(
            update=experiment_flags(experiment, jobs, pending),
        )

    def _build_app(self) -> FastAPI:
        mcp_app = self._mcp_server.http_app(path="/")
        judge_mcp_app = build_judge_http_app(self._judge_mcp_server, self._subagents)

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            """Start and stop both MCP transports with the API."""
            async with mcp_app.lifespan(app), judge_mcp_app.lifespan(app):
                yield

        app = FastAPI(
            title="Inventory Agent API",
            lifespan=lifespan,
        )
        experiment_operations = ExperimentOperations(self._experiments, self._subagents)

        @app.exception_handler(ExperimentServiceUnavailableError)
        async def unavailable(_request: Request, exc: Exception) -> JSONResponse:
            """Report an Arena that is starting or shutting down."""
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": str(exc)},
            )

        @app.get("/api/experiment-statuses", response_model=list[ExperimentStatusDetail])
        async def list_experiment_statuses() -> list[ExperimentStatusDetail]:
            return self._experiments.list_statuses()

        @app.get("/api/experiment-metrics", response_model=list[MetricDefinition])
        async def list_experiment_metrics() -> list[MetricDefinition]:
            return self._experiments.list_metric_definitions()

        @app.get("/api/experiments", response_model=list[ExperimentSummary])
        async def list_experiments() -> list[ExperimentSummary]:
            jobs = self._subagents.list_jobs(alive_only=True)
            return [
                self._summary(
                    experiment,
                    [job for job in jobs if job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) == experiment.id],
                )
                for experiment in self._experiments.list_all()
            ]

        @app.get("/api/experiments/{experiment_id}", response_model=ExperimentActivity)
        async def get_experiment(experiment_id: str) -> ExperimentActivity:
            try:
                experiment = self._experiments.get(experiment_id)
            except ExperimentNotFoundError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_EXPERIMENT_NOT_FOUND) from None
            jobs = self._subagents.list_jobs(launch_metadata={EXPERIMENT_ID_METADATA_KEY: experiment_id})
            return ExperimentActivity.model_validate({
                "experiment": self._summary(experiment, jobs),
                "messages": experiment.messages,
                "jobs": sorted(jobs, key=lambda job: job.created_at),
                "plan_markdown": self._experiments.read_artifact(experiment.plan_md_path),
                "report_markdown": self._experiments.read_artifact(experiment.report_md_path),
            })

        @app.post("/api/experiments/{experiment_id}/messages", response_model=ConversationMessage)
        async def add_experiment_message(
            experiment_id: str,
            arguments: ExperimentMessageCreate,
        ) -> ConversationMessage:
            """Persist a user message for the next worker without dispatching it."""
            try:
                return self._experiments.add_message(
                    experiment_id,
                    arguments.content,
                    message_id=arguments.message_id,
                )
            except ExperimentNotFoundError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_EXPERIMENT_NOT_FOUND) from None
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None

        @app.get("/api/experiments/{experiment_id}/messages")
        async def get_experiment_messages(
            experiment_id: str, offset: int = 0, limit: int = MAX_CONVERSATION_CHARS,
        ) -> Response:
            """Read a bounded character page of the complete experiment transcript."""
            try:
                result = await experiment_operations.get_experiment_messages(experiment_id, offset, limit)
            except ExperimentNotFoundError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_EXPERIMENT_NOT_FOUND) from None
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from None
            return Response(content=result, media_type="application/json")

        @app.post("/api/experiments/{experiment_id}/move", response_model=ExperimentMoveReceipt)
        async def move_experiment(experiment_id: str, arguments: ExperimentMove) -> ExperimentMoveReceipt:
            """Stop the experiment's work, move it to a column, and start that column's subagent."""
            try:
                experiment, job = await self._experiments.move(
                    experiment_id, arguments.column, message=arguments.message, message_id=arguments.message_id,
                )
            except ExperimentNotFoundError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_EXPERIMENT_NOT_FOUND) from None
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
            return ExperimentMoveReceipt(experiment=self._summary(experiment, [] if job is None else [job]), job=job)

        @app.delete("/api/experiments/{experiment_id}")
        async def delete_experiment(experiment_id: str) -> dict[str, object]:
            """Remove an idle experiment record while preserving its artifacts."""
            try:
                experiment = self._experiments.delete(experiment_id)
            except ExperimentNotFoundError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_EXPERIMENT_NOT_FOUND) from None
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
            return {
                "deleted": True,
                "experiment_id": experiment.id,
                "artifacts_preserved": True,
            }

        @app.get("/api/subagent-execution")
        async def get_subagent_execution() -> dict[str, object]:
            """Return where developer and judge runs execute; the Dashboard reads it on each refresh."""
            return self._subagents.execution_summary()

        @app.get("/api/subagent-jobs/{run_id}", response_model=SubagentJobDetail)
        async def get_subagent_job(run_id: str) -> SubagentJobDetail:
            try:
                job = self._subagents.get_job(run_id)
            except KeyError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_JOB_NOT_FOUND) from None
            return SubagentJobDetail(
                job=job,
                activity=self._subagents.list_job_activity(run_id),
                pending_permissions=self._subagents.list_pending_permissions(run_id),
            )

        @app.get("/api/subagent-jobs/{run_id}/activity", response_model=list[SubagentActivity])
        async def list_subagent_job_activity(
            run_id: str, before: int | None = None, limit: int = 100,
        ) -> list[SubagentActivity]:
            """Read one page of a job's saved and live activity, oldest first."""
            try:
                return self._subagents.list_job_activity(run_id, before=before, limit=limit)
            except KeyError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_JOB_NOT_FOUND) from None
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from None

        @app.post(
            "/api/subagent-jobs/{run_id}/permissions/{permission_id}",
            response_model=SubagentPermissionResolution,
        )
        async def resolve_subagent_permission(
            run_id: str,
            permission_id: str,
            decision: SubagentPermissionDecision,
        ) -> SubagentPermissionResolution:
            try:
                await self._subagents.resolve_permission(run_id, permission_id, decision.option_id)
            except KeyError:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_JOB_NOT_FOUND) from None
            except SubagentPermissionError as exc:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
            return SubagentPermissionResolution(permission_id=permission_id, option_id=decision.option_id)

        @app.get("/health", response_model=ServiceStatus)
        async def health() -> ServiceStatus:
            return ServiceStatus(status="healthy")

        @app.get("/ready", response_model=ServiceStatus)
        async def readiness(response: Response) -> ServiceStatus:
            # Ready once both MCP endpoints serve and ended runs advance their experiments.
            ready = (
                self._started
                and self._server is not None
                and self._server.started
                and self._experiments.progression_enabled
            )
            if not ready:
                response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return ServiceStatus(status="ready" if ready else "not-ready")

        @app.get("/events", response_class=StreamingResponse)
        async def events(request: Request) -> StreamingResponse:
            return StreamingResponse(
                self._event_stream(request),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                },
            )

        @app.get("/leaderboard", include_in_schema=False)
        @app.get("/lineage", include_in_schema=False)
        @app.get("/metric-evolution", include_in_schema=False)
        async def dashboard_page() -> FileResponse:
            return FileResponse(_STATIC_DIR / "index.html")

        @app.api_route(
            _JUDGE_MCP_PATH,
            methods=["GET", "POST", "DELETE"],
            include_in_schema=False,
        )
        @app.api_route(
            _MCP_PATH,
            methods=["GET", "POST", "DELETE"],
            include_in_schema=False,
        )
        async def redirect_mcp_root(request: Request) -> RedirectResponse:
            """Redirect each MCP root to its mounted transport."""
            return RedirectResponse(f"{request.url.path}/", status_code=307)

        app.mount(_MCP_PATH, mcp_app, name="mcp")
        app.mount(_JUDGE_MCP_PATH, judge_mcp_app, name="mcp-judge")
        app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="dashboard")
        return app

    async def _event_stream(self, request: Request) -> AsyncIterator[str]:
        queue: asyncio.Queue[AssistantEvent | None] = asyncio.Queue()
        self._event_queues.add(queue)
        try:
            # Flush proxy response headers before waiting for the first event.
            yield ": connected\n\n"
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=_SSE_HEARTBEAT_SECONDS)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if event is None:
                    break
                data = json.dumps(
                    {"topic": event.topic, "payload": event.payload},
                    default=str,
                    separators=(",", ":"),
                )
                yield f"event: {event.topic}\ndata: {data}\n\n"
        finally:
            self._event_queues.discard(queue)
