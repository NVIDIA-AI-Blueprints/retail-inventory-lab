# SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastMCP API transport backed by shared Inventory Agent operations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from functools import wraps
from typing import Annotated, ParamSpec, TypeVar

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from mcp.types import CallToolRequestParams, ToolAnnotations
from pydantic import Field
from typing_extensions import override

from ...helpers import tool_response_json
from ..experiments import ExperimentService, ExperimentSubagent
from ..experiments.conversation import MAX_CONVERSATION_CHARS
from ..experiments.models import MetricValue
from ..experiments.operations import ExperimentOperations
from ..inbox import JudgeInboxService
from ..subagents import (
    SubagentNotConnectedError,
    SubagentPermissionError,
    SubagentService,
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
EventId = Annotated[str, Field(description="Persisted judge inbox event ID.")]
_DISPATCH_MESSAGE_AUTHOR: ContextVar[str] = ContextVar("dispatch_message_author", default="user")

_QUERY_ANNOTATIONS = ToolAnnotations(read_only_hint=True)
_MUTATION_ANNOTATIONS = ToolAnnotations(read_only_hint=False)
JUDGE_LIFECYCLE_TOOL_NAMES = frozenset(
    {
        "dispatch_experiment",
        "finish_experiment",
        "cancel_experiment",
        "block_experiment",
    }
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
        ) as error:
            raise ToolError(str(error)) from error

    return wrapped


class _JudgeActions(Middleware):
    """Enforce the lifecycle-action allowance owned by the judge inbox."""

    def __init__(self, inbox: JudgeInboxService) -> None:
        self._inbox = inbox

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        """Allow one successful lifecycle action during each active review."""
        if context.message.name not in JUDGE_LIFECYCLE_TOOL_NAMES:
            return await call_next(context)
        experiment_id = (context.message.arguments or {}).get("experiment_id", "")
        try:
            with self._inbox.apply_judge_action(experiment_id):
                token = _DISPATCH_MESSAGE_AUTHOR.set("judge")
                try:
                    return await call_next(context)
                finally:
                    _DISPATCH_MESSAGE_AUTHOR.reset(token)
        except ValueError as error:
            raise ToolError(str(error)) from error


def build_mcp_server(
    experiments: ExperimentService,
    subagents: SubagentService,
    judge_inbox: JudgeInboxService,
) -> FastMCP:
    """Build the manager-facing MCP server from owning services."""
    server = FastMCP("Inventory Agent Tools")
    experiment_operations = ExperimentOperations(experiments, subagents, judge_inbox)
    subagent_operations = SubagentOperations(subagents, judge_inbox)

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
        """Remove an idle experiment record while preserving its files."""
        return await experiment_operations.delete_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def cancel_experiment(experiment_id: ExperimentId) -> str:
        """Stop active experiment work and finish the experiment as failed."""
        return await experiment_operations.cancel_experiment(experiment_id)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def finish_experiment(
        experiment_id: ExperimentId,
        metrics: dict[str, MetricValue],
    ) -> str:
        """Use the persisted report and mark an experiment successful."""
        return await experiment_operations.finish_experiment(experiment_id, metrics)

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def block_experiment(experiment_id: ExperimentId, message: BlockMessage) -> str:
        """Block an experiment's pending judge item with an actionable message."""
        return await experiment_operations.block_experiment(experiment_id, message)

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
            message_author=_DISPATCH_MESSAGE_AUTHOR.get(),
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
    async def stop_subagent(
        subagent_name: SubagentName,
        thread_id: Annotated[str, Field(description="Subagent backend thread ID to stop.")],
    ) -> str:
        """Stop a running subagent thread."""
        return await subagent_operations.stop_subagent(subagent_name, thread_id)

    @server.tool(tags={"query"}, annotations=_QUERY_ANNOTATIONS)
    @_tool_errors
    async def list_blocked_judge_items(experiment_id: ExperimentId | None = None) -> str:
        """List blocked judge actions, optionally for one experiment."""
        return tool_response_json([item.model_dump(mode="json") for item in judge_inbox.list_blocked(experiment_id)])

    @server.tool(tags={"mutation"}, annotations=_MUTATION_ANNOTATIONS)
    @_tool_errors
    async def resume_judge_item(event_id: EventId) -> str:
        """Retry a blocked judge item after its reported cause has been fixed."""
        try:
            judge_inbox.resume(event_id)
        except (KeyError, ValueError) as error:
            raise ToolError(tool_response_json({"error": str(error), "event_id": event_id})) from error
        return "success"

    return server


def build_judge_mcp_server(server: FastMCP, judge_inbox: JudgeInboxService) -> FastMCP:
    """Expose judge lifecycle tools with a shared server-side action limit."""
    judge = FastMCP("Inventory Agent Judge Tools", middleware=[_JudgeActions(judge_inbox)])
    judge.mount(server)
    judge.enable(names={*JUDGE_LIFECYCLE_TOOL_NAMES, "list_experiment_metrics"}, only=True)
    return judge
