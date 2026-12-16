# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastMCP transports backed by shared experiment and subagent operations.

``/mcp`` serves the manager's tools. ``/mcp-judge/`` serves only requests that
carry the per-run credential of a live run. It binds that run and its
experiment, offers read-only tools for the experiment, and lets the run move
or block it while the run is still the experiment's current run.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Annotated, Any, Literal, ParamSpec, TypeVar

from fastmcp import FastMCP
from fastmcp.exceptions import McpError, ToolError
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.http import StarletteWithLifespan
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from mcp.types import INVALID_REQUEST, ToolAnnotations
from pydantic import Field
from starlette.datastructures import Headers
from starlette.middleware import Middleware as ASGIMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from typing_extensions import override

from ...helpers import MAX_CONVERSATION_CHARS, tool_response_json
from ..experiments import ExperimentStatus
from ..experiments.errors import ExperimentServiceUnavailableError
from ..experiments.operations import ExperimentOperations
from ..experiments.service import EXPERIMENT_ID_METADATA_KEY, ExperimentService
from ..subagents import ARENA_TOKEN_HEADER, SubagentService
from ..subagents.errors import SubagentPermissionError
from ..subagents.operations import SubagentOperations

ExperimentId = Annotated[str, Field(description="Experiment id.")]
ExperimentName = Annotated[str, Field(description="Human-readable experiment name.")]
ExperimentSlug = Annotated[
    str,
    Field(description="Single path segment used for experiment artifact names."),
]
ParentExperimentId = Annotated[
    str | None,
    Field(description="Parent experiment id; required after the first experiment."),
]
BlockReason = Annotated[str, Field(description="Actionable reason the experiment requires human intervention.")]
RunId = Annotated[str, Field(description="Persisted subagent run ID.")]
OptionalRunId = Annotated[str | None, Field(description="Optional persisted subagent run ID filter.")]
PermissionId = Annotated[str, Field(description="Pending ACP permission request ID.")]
PermissionOptionId = Annotated[str, Field(description="Option ID offered by the pending permission request.")]
SubagentName = Annotated[str, Field(description="Configured subagent name.")]
ConversationOffset = Annotated[int, Field(ge=0, description="Character offset in the full conversation.")]
ConversationLimit = Annotated[
    int, Field(ge=1, le=MAX_CONVERSATION_CHARS, description="Maximum characters to return."),
]

_QUERY_ANNOTATIONS = ToolAnnotations(read_only_hint=True)
_MUTATION_ANNOTATIONS = ToolAnnotations(read_only_hint=False)
_UNAUTHENTICATED = f"The judge endpoint requires the {ARENA_TOKEN_HEADER} credential of a live Arena run."
_JUDGE_RECEIPT = (
    "Your decision is applied and ends your review. Reply with a brief summary and make no further tool calls."
)

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _tool_errors(function: Callable[_P, Awaitable[_R]]) -> Callable[_P, Awaitable[_R]]:
    """Expose service rejection messages as MCP tool errors."""

    @wraps(function)
    async def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        try:
            return await function(*args, **kwargs)
        except (
            KeyError, ValueError, FileExistsError, ExperimentServiceUnavailableError, SubagentPermissionError,
        ) as error:
            raise ToolError(str(error)) from error

    return wrapped


def build_mcp_server(experiments: ExperimentService, subagents: SubagentService) -> FastMCP:
    """Build the manager-facing MCP server from owning services."""
    server = FastMCP("Inventory Agent Tools")
    experiment_operations = ExperimentOperations(experiments, subagents)
    subagent_operations = SubagentOperations(subagents)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_experiments() -> str:
        """List all tracked experiments."""
        return await experiment_operations.list_experiments()

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_experiment_metrics() -> str:
        """List configured metric keys, bounds, formats, and ranking metadata."""
        return await experiment_operations.list_experiment_metrics()

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment(experiment_id: ExperimentId) -> str:
        """Return one tracked experiment by id."""
        return await experiment_operations.get_experiment(experiment_id)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment_activity(experiment_id: ExperimentId) -> str:
        """Return the shared conversation, artifacts, and linked jobs, oldest first."""
        return await experiment_operations.get_experiment_activity(experiment_id)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment_messages(
        experiment_id: ExperimentId,
        offset: ConversationOffset = 0,
        limit: ConversationLimit = MAX_CONVERSATION_CHARS,
    ) -> str:
        """Read older conversation text; follow next_offset until it is null."""
        return await experiment_operations.get_experiment_messages(experiment_id, offset, limit)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def add_experiment_message(
        experiment_id: ExperimentId,
        content: Annotated[str, Field(description="User message to append to the experiment conversation.")],
        message_id: Annotated[
            str | None,
            Field(description="Optional stable ID; a repeated ID returns the saved message and is not sent again."),
        ] = None,
    ) -> str:
        """Add a user message without moving the experiment or stopping its work.

        The message joins the conversation, so later runs read it with the history. If the experiment's current
        run is live on an agent that supports steering, Arena also sends the message into that run; a failed or
        unconfirmed send adds an Arena notice to the conversation. In idle Success or Fail, the assistant answers.
        """
        return await experiment_operations.add_experiment_message(experiment_id, content, message_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def create_experiment(
        name: ExperimentName,
        slug: ExperimentSlug,
        parent_id: ParentExperimentId = None,
    ) -> str:
        """Create a draft experiment record and its standard artifacts."""
        return await experiment_operations.create_experiment(name, slug, parent_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def update_experiment(
        experiment_id: ExperimentId,
        name: str | None = None,
        parent_id: ParentExperimentId = None,
    ) -> str:
        """Update an experiment's editable metadata."""
        return await experiment_operations.update_experiment(experiment_id, name, parent_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def delete_experiment(experiment_id: ExperimentId) -> str:
        """Remove an idle experiment record while preserving its files."""
        return await experiment_operations.delete_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def move_experiment(
        experiment_id: ExperimentId,
        column: Annotated[
            ExperimentStatus,
            Field(description=(
                "Target column. DEVELOP, EVALUATE, and JUDGE start that stage's subagent; DRAFT pauses and "
                "starts a new experiment run; SUCCESS and FAIL finish, and SUCCESS requires this run's evaluation. "
                "Moving into the current column retries it."
            )),
        ],
        message: Annotated[
            str | None,
            Field(description="Optional message added to the conversation before the column's subagent starts."),
        ] = None,
        message_id: Annotated[
            str | None,
            Field(description="Optional message ID; repeating the message with it returns the current state."),
        ] = None,
    ) -> str:
        """Stop the experiment's work and move it to a column; Arena then advances it automatically."""
        return await experiment_operations.move_experiment(experiment_id, column, message, message_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def block_experiment(experiment_id: ExperimentId, reason: BlockReason) -> str:
        """Stop the experiment's work and hold its stage until it is moved again."""
        return await experiment_operations.block_experiment(experiment_id, reason)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_subagents() -> str:
        """List configured subagents by name and backend type."""
        return await subagent_operations.list_subagents()

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_subagent_status(subagent_name: SubagentName) -> str:
        """Return runtime status for a configured subagent."""
        return await subagent_operations.get_subagent_status(subagent_name)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_subagent_job(run_id: RunId) -> str:
        """Return a persisted subagent job by run ID."""
        return await subagent_operations.get_subagent_job(run_id)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_subagent_jobs(alive_only: bool = False) -> str:
        """Return persisted subagent jobs, optionally limited to alive jobs."""
        return await subagent_operations.list_subagent_jobs(alive_only)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_pending_subagent_permissions(run_id: OptionalRunId = None) -> str:
        """List unresolved subagent permissions and the choices offered to the user."""
        return await subagent_operations.list_pending_subagent_permissions(run_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def resolve_subagent_permission(
        run_id: RunId,
        permission_id: PermissionId,
        option_id: PermissionOptionId,
    ) -> str:
        """Submit an option explicitly selected by the user for a pending permission."""
        return await subagent_operations.resolve_subagent_permission(run_id, permission_id, option_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def stop_subagent(run_id: RunId) -> str:
        """Stop a running subagent run; stopping an experiment's current run blocks its column."""
        return await subagent_operations.stop_subagent(run_id)

    return server


## JUDGE ENDPOINT


@dataclass(frozen=True, slots=True)
class _BoundRun:
    """The live run that authenticated a judge endpoint request, and its experiment."""

    run_id: str
    experiment_id: str


_BOUND_RUN: ContextVar[_BoundRun | None] = ContextVar("arena_bound_run", default=None)


def _authenticate(subagents: SubagentService, token: str | None) -> _BoundRun | None:
    """Return the live, experiment-linked run that a credential belongs to."""
    run_id = subagents.resolve_session_token(token)
    if run_id is None:
        return None
    experiment_id = subagents.get_job(run_id).launch_metadata.get(EXPERIMENT_ID_METADATA_KEY)
    return _BoundRun(run_id, experiment_id) if isinstance(experiment_id, str) and experiment_id else None


class _BindRun(Middleware):
    """Authenticate every judge MCP request and bind its run for the tool handlers."""

    def __init__(self, subagents: SubagentService) -> None:
        self._subagents: SubagentService = subagents

    @override
    async def on_request(self, context: MiddlewareContext[Any], call_next: CallNext[Any, Any]) -> Any:
        """Reject requests without a live credential; bind the run while handling the rest."""
        # Header names arrive lowercased; requests outside HTTP carry no credential.
        run = _authenticate(self._subagents, get_http_headers().get(ARENA_TOKEN_HEADER.lower()))
        if run is None:
            raise McpError(code=INVALID_REQUEST, message=_UNAUTHENTICATED)
        binding = _BOUND_RUN.set(run)
        try:
            return await call_next(context)
        finally:
            _BOUND_RUN.reset(binding)


class _CredentialGate:
    """Answer judge endpoint HTTP requests without a live credential before MCP handles them.

    OAuth discovery paths answer 404: the endpoint uses per-run credentials, not OAuth.
    """

    def __init__(self, app: ASGIApp, subagents: SubagentService) -> None:
        self._app: ASGIApp = app
        self._subagents: SubagentService = subagents

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass authenticated HTTP requests and every non-HTTP scope to the MCP transport."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        if "/.well-known" in str(scope.get("path", "")):
            response = JSONResponse({"detail": "Not Found"}, status_code=404)
        elif _authenticate(self._subagents, Headers(scope=scope).get(ARENA_TOKEN_HEADER)) is None:
            response = JSONResponse({"detail": _UNAUTHENTICATED}, status_code=401)
        else:
            await self._app(scope, receive, send)
            return
        await response(scope, receive, send)


def _bound_run(experiment_id: str | None = None) -> _BoundRun:
    """Return the authenticated run, requiring any experiment argument to be its own."""
    run = _BOUND_RUN.get()
    if run is None:
        raise ToolError(_UNAUTHENTICATED)
    if experiment_id is not None and experiment_id != run.experiment_id:
        raise ToolError(f"This run reviews experiment {run.experiment_id}; it cannot use experiment {experiment_id}.")
    return run


def build_judge_mcp_server(experiments: ExperimentService, subagents: SubagentService) -> FastMCP:
    """Build the judge tools, limited to the authenticated run's experiment.

    Read-only tools are annotated as such. The experiment service accepts a
    move or block only from the experiment's current run, so the first one
    ends the run's authority.
    """
    judge = FastMCP("Inventory Agent Judge Tools", middleware=[_BindRun(subagents)])
    experiment_operations = ExperimentOperations(experiments, subagents)
    subagent_operations = SubagentOperations(subagents)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment(experiment_id: ExperimentId) -> str:
        """Return the experiment under review with its recent conversation."""
        _bound_run(experiment_id)
        return await experiment_operations.get_experiment(experiment_id)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment_messages(
        experiment_id: ExperimentId,
        offset: ConversationOffset = 0,
        limit: ConversationLimit = MAX_CONVERSATION_CHARS,
    ) -> str:
        """Read the full conversation of the experiment under review; follow next_offset until it is null."""
        _bound_run(experiment_id)
        return await experiment_operations.get_experiment_messages(experiment_id, offset, limit)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_subagent_job(run_id: RunId) -> str:
        """Return a job of the experiment under review, such as its evaluation and final response."""
        run = _bound_run()
        if subagents.get_job(run_id).launch_metadata.get(EXPERIMENT_ID_METADATA_KEY) != run.experiment_id:
            raise ToolError(f"Subagent job {run_id} is not part of experiment {run.experiment_id}.")
        return await subagent_operations.get_subagent_job(run_id)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_experiment_metrics() -> str:
        """List configured metric keys, bounds, formats, and ranking metadata."""
        _bound_run()
        return await experiment_operations.list_experiment_metrics()

    @judge.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def move_experiment(
        experiment_id: ExperimentId,
        column: Annotated[
            Literal["DEVELOP", "SUCCESS", "FAIL"],
            Field(description="SUCCESS finishes the experiment, DEVELOP sends it back, and FAIL fails it."),
        ],
        message: Annotated[
            str,
            Field(description="Your reason; for DEVELOP, exactly what the developer must fix."),
        ],
    ) -> str:
        """Move the reviewed experiment once; this ends your review."""
        run = _bound_run(experiment_id)
        await experiment_operations.move_experiment(
            experiment_id, ExperimentStatus[column], message, actor_run_id=run.run_id,
        )
        return tool_response_json({"experiment_id": experiment_id, "column": column, "message": _JUDGE_RECEIPT})

    @judge.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def block_experiment(experiment_id: ExperimentId, reason: BlockReason) -> str:
        """Block the reviewed experiment until a person intervenes; this ends your review."""
        run = _bound_run(experiment_id)
        await experiment_operations.block_experiment(experiment_id, reason, actor_run_id=run.run_id)
        return tool_response_json({"experiment_id": experiment_id, "blocked": True, "message": _JUDGE_RECEIPT})

    return judge


def build_judge_http_app(judge: FastMCP, subagents: SubagentService) -> StarletteWithLifespan:
    """Serve the judge tools over streamable HTTP behind the per-run credential gate."""
    return judge.http_app(path="/", middleware=[ASGIMiddleware(_CredentialGate, subagents=subagents)])
