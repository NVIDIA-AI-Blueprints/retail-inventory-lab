# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastMCP transports backed by shared Inventory Agent operations.

The manager server at ``/mcp`` exposes every Arena tool. The judge server at
``/mcp-judge`` accepts only requests that carry the per-run credential of a
live judge run, binds that run and its experiment for the tool handlers, and
offers read-only tools plus the four lifecycle tools, all limited to the bound
experiment. The owning service allows the experiment's current review one
lifecycle action and records it in the same write as the transition.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from typing import Annotated, Any, Literal, ParamSpec, TypeVar

from fastmcp import FastMCP
from fastmcp.exceptions import McpError, ToolError
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.http import StarletteWithLifespan
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from mcp.types import ToolAnnotations
from mcp_types import INVALID_REQUEST
from pydantic import Field
from starlette.datastructures import Headers
from starlette.middleware import Middleware as ASGIMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from typing_extensions import override

from ...helpers import tool_response_json
from ..experiments import Experiment, ExperimentService, ExperimentSubagent
from ..experiments.conversation import MAX_CONVERSATION_CHARS
from ..experiments.operations import ExperimentOperations
from ..experiments.service import EXPERIMENT_ID_METADATA_KEY, REVIEW_SEND_BACK_LIMIT
from ..subagents import (
    JUDGE_TOKEN_HEADER,
    SubagentNotConnectedError,
    SubagentPermissionError,
    SubagentRunStoppedError,
    SubagentService,
    SubagentServiceClosingError,
    SubagentSteeringError,
    SubagentThreadBusyError,
)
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
BlockMessage = Annotated[str, Field(description="Actionable reason the experiment requires human intervention.")]
ThreadId = Annotated[
    str | None,
    Field(description="Existing resumable developer thread ID."),
]
RunId = Annotated[str, Field(description="Persisted subagent run ID.")]
OptionalRunId = Annotated[str | None, Field(description="Optional persisted subagent run ID filter.")]
PermissionId = Annotated[str, Field(description="Pending ACP permission request ID.")]
PermissionOptionId = Annotated[str, Field(description="Option ID offered by the pending permission request.")]
SubagentName = Annotated[str, Field(description="Configured subagent name.")]
UserMessage = Annotated[str, Field(description="User message to add to the run's experiment conversation and send.")]
UserMessageId = Annotated[
    str,
    Field(description="Stable ID for this message; repeating it returns the first result without sending again."),
]

_QUERY_ANNOTATIONS = ToolAnnotations(read_only_hint=True)
_MUTATION_ANNOTATIONS = ToolAnnotations(read_only_hint=False)
_UNAUTHENTICATED_JUDGE = (
    f"The judge endpoint requires the {JUDGE_TOKEN_HEADER} credential of a live judge run."
)
_JUDGE_REPLY_HINT = (
    "This review's one lifecycle action is applied. Reply with a brief summary of your decision "
    "and make no further tool calls."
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
            KeyError, ValueError, FileExistsError,
            SubagentNotConnectedError, SubagentPermissionError, SubagentThreadBusyError,
            SubagentSteeringError, SubagentServiceClosingError, SubagentRunStoppedError,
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
        """Return the shared conversation, artifacts, and linked worker jobs."""
        return await experiment_operations.get_experiment_activity(experiment_id)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment_messages(
        experiment_id: ExperimentId,
        offset: Annotated[int, Field(ge=0, description="Character offset in the full conversation.")] = 0,
        limit: Annotated[
            int, Field(ge=1, le=MAX_CONVERSATION_CHARS, description="Maximum characters to return."),
        ] = MAX_CONVERSATION_CHARS,
    ) -> str:
        """Read older conversation text; follow next_offset until it is null."""
        return await experiment_operations.get_experiment_messages(experiment_id, offset, limit)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def add_experiment_message(
        experiment_id: ExperimentId,
        content: Annotated[str, Field(description="User message to append to the experiment conversation.")],
        message_id: Annotated[
            str | None, Field(description="Optional stable ID to prevent duplicate messages."),
        ] = None,
    ) -> str:
        """Add a user message without dispatching a worker; future runs receive it."""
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
        return await experiment_operations.update_experiment(
            experiment_id,
            name,
            parent_id,
        )

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def pause_experiment(experiment_id: ExperimentId) -> str:
        """Stop active experiment work and return the experiment to draft."""
        return await experiment_operations.pause_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def restart_experiment(experiment_id: ExperimentId) -> str:
        """Stop linked work and reset an experiment to a clean draft."""
        return await experiment_operations.restart_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def delete_experiment(experiment_id: ExperimentId) -> str:
        """Remove an idle experiment record while preserving its files; a running review is stopped."""
        return await experiment_operations.delete_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def cancel_experiment(experiment_id: ExperimentId) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        return await experiment_operations.cancel_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def finish_experiment(experiment_id: ExperimentId) -> str:
        """Promote the evaluated candidate's provisional metrics and mark the experiment successful.

        This is the user's override of the judge review and stops a running review.
        """
        return await experiment_operations.finish_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def block_experiment(experiment_id: ExperimentId, message: BlockMessage) -> str:
        """Hold the experiment's Develop, Evaluate, or Judge stage until a retry or another manual action."""
        return await experiment_operations.block_experiment(experiment_id, message)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def retry_experiment(
        experiment_id: ExperimentId,
        expected_block_created_at: Annotated[
            datetime | None,
            Field(description=(
                "Optional created_at of the block you reviewed; the retry is rejected if the block has changed."
            )),
        ] = None,
    ) -> str:
        """Clear a block and dispatch the role its stage needs; a Judge retry starts a new review."""
        return await experiment_operations.retry_experiment(
            experiment_id, expected_block_created_at=expected_block_created_at,
        )

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def dispatch_experiment(
        experiment_id: ExperimentId,
        subagent: Annotated[
            ExperimentSubagent,
            Field(description="Worker role: developer agent or evaluator process."),
        ],
        message: Annotated[
            str | None,
            Field(description="Optional message to append to the shared experiment conversation before dispatch."),
        ] = None,
        message_id: Annotated[
            str | None, Field(description="Optional stable ID to prevent duplicate dispatch messages."),
        ] = None,
        thread_id: ThreadId = None,
    ) -> str:
        """Dispatch a worker with the shared conversation; evaluation ignores its text."""
        return await experiment_operations.dispatch_experiment(
            experiment_id,
            subagent,
            message=message,
            thread_id=thread_id,
            message_id=message_id,
        )

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def continue_experiment_job(
        experiment_id: ExperimentId,
        run_id: RunId,
        message: Annotated[str, Field(description="Message to append before continuing the interrupted worker.")],
    ) -> str:
        """Continue an interrupted linked job and preserve experiment history."""
        return await experiment_operations.continue_experiment_job(
            experiment_id,
            run_id,
            message,
        )

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def steer_subagent(run_id: RunId, message: UserMessage, message_id: UserMessageId) -> str:
        """Send a message to a running developer or judge turn without stopping it.

        Works only when get_subagent_job reports steering_status.supported. The
        result's outcome reports whether the agent accepted the message.
        """
        return await experiment_operations.steer_subagent(run_id, message, message_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def stop_and_send_subagent(run_id: RunId, message: UserMessage, message_id: UserMessageId) -> str:
        """Stop a running developer or judge and send the message to a new run of the same role.

        The developer resumes its thread. A judge that has not acted is replaced
        by a new review. The evaluation process cannot receive messages.
        """
        return await experiment_operations.stop_and_send_subagent(run_id, message, message_id)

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
        """Return a persisted subagent job by run ID and whether it accepts live steering now."""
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
    async def stop_subagent(
        subagent_name: SubagentName,
        thread_id: Annotated[str, Field(description="Subagent backend thread ID to stop.")],
    ) -> str:
        """Stop a running subagent thread."""
        return await subagent_operations.stop_subagent(subagent_name, thread_id)

    return server


## JUDGE ENDPOINT


@dataclass(frozen=True, slots=True)
class JudgeRun:
    """The live judge run that authenticated the current judge endpoint request."""

    run_id: str
    experiment_id: str


_JUDGE_RUN: ContextVar[JudgeRun | None] = ContextVar("judge_run", default=None)


def authenticate_judge_run(subagents: SubagentService, token: str | None) -> JudgeRun | None:
    """Return the live, experiment-linked judge run that a credential belongs to.

    Resolution takes no lock: it succeeds while the run's session is still
    being created, so the agent can initialize its MCP connection.
    """
    run_id = subagents.resolve_judge_token(token)
    if run_id is None:
        return None
    try:
        job = subagents.get_job(run_id)
    except KeyError:
        return None
    experiment_id = job.launch_metadata.get(EXPERIMENT_ID_METADATA_KEY)
    if not isinstance(experiment_id, str) or not experiment_id:
        return None
    return JudgeRun(run_id=run_id, experiment_id=experiment_id)


class _JudgeCredential(Middleware):
    """Authenticate every judge endpoint request and bind its run for the tool handlers."""

    def __init__(self, subagents: SubagentService) -> None:
        self._subagents: SubagentService = subagents

    @override
    async def on_request(self, context: MiddlewareContext[Any], call_next: CallNext[Any, Any]) -> Any:
        """Reject requests without a live judge credential; bind the run while handling the rest."""
        # Header names arrive lowercased; requests outside HTTP carry no credential.
        token = get_http_headers().get(JUDGE_TOKEN_HEADER.lower())
        run = authenticate_judge_run(self._subagents, token)
        if run is None:
            raise McpError(code=INVALID_REQUEST, message=_UNAUTHENTICATED_JUDGE)
        binding = _JUDGE_RUN.set(run)
        try:
            return await call_next(context)
        finally:
            _JUDGE_RUN.reset(binding)


class JudgeCredentialGate:
    """Reject judge endpoint HTTP requests without a live judge credential before MCP handles them.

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
        path = str(scope.get("path", ""))
        if "/.well-known/" in path or path.endswith("/.well-known"):
            response = JSONResponse({"detail": "Not Found"}, status_code=404)
        elif authenticate_judge_run(self._subagents, Headers(scope=scope).get(JUDGE_TOKEN_HEADER)) is None:
            response = JSONResponse({"detail": _UNAUTHENTICATED_JUDGE}, status_code=401)
        else:
            await self._app(scope, receive, send)
            return
        await response(scope, receive, send)


def _bound_judge_run(experiment_id: str | None = None) -> JudgeRun:
    """Return the authenticated judge run, requiring any experiment argument to be its own."""
    run = _JUDGE_RUN.get()
    if run is None:
        raise ToolError(_UNAUTHENTICATED_JUDGE)
    if experiment_id is not None and experiment_id != run.experiment_id:
        raise ToolError(
            f"This judge run reviews experiment {run.experiment_id}; it cannot use experiment {experiment_id}."
        )
    return run


def _judge_receipt(tool: str, experiment: Experiment, message: str, **details: object) -> str:
    """Describe an applied lifecycle action to the judge that applied it."""
    return tool_response_json({
        "applied": tool,
        "experiment_id": experiment.id,
        "status": experiment.status.value,
        **details,
        "message": f"{message} {_JUDGE_REPLY_HINT}",
    })


def build_judge_mcp_server(experiments: ExperimentService, subagents: SubagentService) -> FastMCP:
    """Build the judge endpoint's tools, limited to the authenticated run's experiment.

    Read-only tools are annotated as such so the agent can call them without
    approval. Each lifecycle tool acts as the bound run; the experiment service
    accepts it only from the experiment's current, running review, once.
    """
    judge = FastMCP("Inventory Agent Judge Tools", middleware=[_JudgeCredential(subagents)])
    experiment_operations = ExperimentOperations(experiments, subagents)
    subagent_operations = SubagentOperations(subagents)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment(experiment_id: ExperimentId) -> str:
        """Return the experiment under review with its recent conversation."""
        _bound_judge_run(experiment_id)
        return await experiment_operations.get_experiment(experiment_id)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_experiment_messages(
        experiment_id: ExperimentId,
        offset: Annotated[int, Field(ge=0, description="Character offset in the full conversation.")] = 0,
        limit: Annotated[
            int, Field(ge=1, le=MAX_CONVERSATION_CHARS, description="Maximum characters to return."),
        ] = MAX_CONVERSATION_CHARS,
    ) -> str:
        """Read the full conversation of the experiment under review; follow next_offset until it is null."""
        _bound_judge_run(experiment_id)
        return await experiment_operations.get_experiment_messages(experiment_id, offset, limit)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def get_subagent_job(run_id: RunId) -> str:
        """Return a job of the experiment under review, such as its evaluation and final response."""
        run = _bound_judge_run()
        try:
            linked = subagents.get_job(run_id).launch_metadata.get(EXPERIMENT_ID_METADATA_KEY)
        except KeyError:
            linked = None
        if linked != run.experiment_id:
            raise ToolError(f"Subagent job {run_id} is not part of experiment {run.experiment_id}.")
        return await subagent_operations.get_subagent_job(run_id)

    @judge.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_experiment_metrics() -> str:
        """List configured metric keys, bounds, formats, and ranking metadata."""
        _bound_judge_run()
        return await experiment_operations.list_experiment_metrics()

    @judge.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def finish_experiment(experiment_id: ExperimentId) -> str:
        """Finish the reviewed experiment as successful; Arena promotes its provisional metrics.

        Call this when the integrity checks pass and the evidence the plan
        requests exists. A review applies exactly one lifecycle tool, once.
        """
        run = _bound_judge_run(experiment_id)
        experiment = await experiments.finish(experiment_id, actor_run_id=run.run_id)
        return _judge_receipt(
            "finish_experiment", experiment,
            f"Experiment {experiment_id} finished as successful; its evaluated metrics are now official.",
            metrics=experiment.metrics,
        )

    @judge.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def cancel_experiment(
        experiment_id: ExperimentId,
        reason: Annotated[
            str, Field(description="Why the experiment fails, such as the integrity violation that was found."),
        ],
    ) -> str:
        """Fail the reviewed experiment for an integrity violation or a problem development cannot fix.

        The developer's report is kept. A review applies exactly one lifecycle tool, once.
        """
        run = _bound_judge_run(experiment_id)
        experiment = await experiments.cancel(experiment_id, reason=reason, actor_run_id=run.run_id)
        return _judge_receipt(
            "cancel_experiment", experiment,
            f"Experiment {experiment_id} finished as failed with your reason; the developer's report is kept.",
        )

    @judge.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def dispatch_experiment(
        experiment_id: ExperimentId,
        message: Annotated[str, Field(description="Feedback that states exactly what the developer must fix.")],
        subagent: Annotated[
            Literal["developer"],
            Field(description="Always developer; the judge cannot dispatch the evaluator."),
        ] = "developer",
    ) -> str:
        """Send the reviewed experiment back to the developer with feedback for a correctable problem.

        Once the review send-backs are used, this finishes the experiment as
        failed with the feedback as the reason. A review applies exactly one
        lifecycle tool, once.
        """
        run = _bound_judge_run(experiment_id)
        job = await experiments.dispatch(experiment_id, subagent, message=message, actor_run_id=run.run_id)
        experiment = experiments.get(experiment_id)
        if job.run_id == run.run_id:
            return _judge_receipt(
                "dispatch_experiment", experiment,
                f"All {REVIEW_SEND_BACK_LIMIT} review send-backs were already used, so Arena finished experiment "
                f"{experiment_id} as failed with your feedback as the reason.",
                outcome="failed",
                review_send_backs=experiment.review_send_backs,
            )
        return _judge_receipt(
            "dispatch_experiment", experiment,
            f"Experiment {experiment_id} went back to the developer with your feedback "
            f"(send-back {experiment.review_send_backs} of {REVIEW_SEND_BACK_LIMIT}). Arena evaluates and "
            "reviews the revised candidate again after development.",
            outcome="sent_back",
            developer_run_id=job.run_id,
            review_send_backs=experiment.review_send_backs,
            remaining_send_backs=max(0, REVIEW_SEND_BACK_LIMIT - experiment.review_send_backs),
        )

    @judge.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def block_experiment(experiment_id: ExperimentId, message: BlockMessage) -> str:
        """Block the review until a person intervenes, for example to fix infrastructure or a credential.

        A person retries the review afterward. A review applies exactly one lifecycle tool, once.
        """
        run = _bound_judge_run(experiment_id)
        experiment = await experiments.block(experiment_id, message, actor_run_id=run.run_id)
        return _judge_receipt(
            "block_experiment", experiment,
            f"Experiment {experiment_id} is blocked at the Judge stage until a person retries the review.",
            block=None if experiment.block is None else experiment.block.model_dump(mode="json"),
        )

    return judge


def build_judge_http_app(judge: FastMCP, subagents: SubagentService) -> StarletteWithLifespan:
    """Serve the judge tools over streamable HTTP behind the per-run credential gate."""
    return judge.http_app(path="/", middleware=[ASGIMiddleware(JudgeCredentialGate, subagents=subagents)])
