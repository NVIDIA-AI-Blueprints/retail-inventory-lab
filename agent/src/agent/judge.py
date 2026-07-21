"""Build the isolated DeepAgents judge for experiment progression decisions."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.protocol import EditResult, FileUploadResponse, WriteResult
from langchain.agents.middleware import AgentMiddleware, ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.types import AgentState, InputAgentState, ModelRequest, ModelResponse, OutputAgentState
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from .. import config
from ..experiments import ExperimentMiddleware, ExperimentService
from ..experiments.models import ExperimentKPIs, ExperimentStatus
from ..subagents import SubagentMiddleware, SubagentService
from .agent import _build_chat_model
from .middleware import DateTimeMiddleware, EmptyModelResponseRetryMiddleware

_READ_ONLY_EXPERIMENT_TOOLS = frozenset({"list_experiments", "get_experiment", "get_experiment_activity"})
_READ_ONLY_SUBAGENT_TOOLS = frozenset(
    {"list_subagents", "get_subagent_status", "get_subagent_job", "list_subagent_jobs"}
)

JUDGE_SYSTEM_PROMPT = """You are the Inventory Agent experiment judge.

After a subagent job finishes, independently evaluate the persisted job result,
experiment activity, plan, and relevant project evidence. Decide the next
experiment actions, but do not apply them. Return only the structured decision
requested by the response schema.

You may read the project and may revise files under /plans. All other project
files are read-only. You cannot run shell commands. Experiment and subagent
query tools are read-only; express dispatches, lifecycle changes, finalization,
and other durable mutations as decision actions for the core coordinator.

Base decisions on persisted experiment state rather than the interactive
manager conversation. Do not produce user-facing messages.
"""


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """Filesystem backend that permits reads and searches while denying writes."""

    def write(self, file_path: str, content: str) -> WriteResult:
        """Deny writes to a read-only filesystem route."""
        return WriteResult(error="permission_denied", path=file_path)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        """Deny edits to a read-only filesystem route."""
        return EditResult(error="permission_denied", path=file_path, occurrences=None)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Deny uploads to a read-only filesystem route."""
        return [FileUploadResponse(path=file_path, error="permission_denied") for file_path, _content in files]


class UpdatePlanAction(BaseModel):
    """Replace the experiment plan with reviewed Markdown."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["update_plan"]
    markdown: str = Field(min_length=1)


class DispatchResearchAction(BaseModel):
    """Request another research step."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["dispatch_research"]
    prompt: str = Field(min_length=1)


class DispatchDevelopmentAction(BaseModel):
    """Request another development or evaluation step."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["dispatch_development"]
    prompt: str = Field(min_length=1)
    thread_id: str | None = Field(default=None, min_length=1)


class SetStatusAction(BaseModel):
    """Move an experiment to a nonterminal lifecycle status."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["set_status"]
    status: Literal[
        ExperimentStatus.DRAFT,
        ExperimentStatus.RESEARCH,
        ExperimentStatus.DEVELOP,
        ExperimentStatus.EVALUATE,
    ]


class FinalizeAction(BaseModel):
    """Finalize an experiment with its report and promoted KPIs."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["finalize"]
    status: Literal[ExperimentStatus.SUCCESS, ExperimentStatus.FAIL]
    report_markdown: str = Field(min_length=1)
    kpis: ExperimentKPIs = Field(default_factory=ExperimentKPIs)


class WaitAction(BaseModel):
    """Leave the experiment unchanged pending more information."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["wait"]
    reason: str = Field(min_length=1)


JudgeAction: TypeAlias = Annotated[
    UpdatePlanAction
    | DispatchResearchAction
    | DispatchDevelopmentAction
    | SetStatusAction
    | FinalizeAction
    | WaitAction,
    Field(discriminator="action"),
]


class JudgeDecision(BaseModel):
    """Validated actions proposed for one completed subagent job."""

    model_config = ConfigDict(extra="forbid")

    completion_run_id: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    actions: list[JudgeAction] = Field(min_length=1)


JudgeGraph = CompiledStateGraph[AgentState[JudgeDecision], None, InputAgentState, OutputAgentState[JudgeDecision]]


class _JudgeToolBoundaryMiddleware(AgentMiddleware[Any, Any, Any]):
    """Hide shell execution and nested-agent delegation from the judge model."""

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        hidden_tools = {"execute", "task"}
        visible_tools = [
            tool
            for tool in request.tools
            if (tool.get("name") if isinstance(tool, dict) else tool.name) not in hidden_tools
        ]
        return await handler(request.override(tools=visible_tools))


def _judge_system_prompt(requested_cwd: str | Path | None) -> str:
    """Add differing invocation-directory context to the judge prompt."""
    if requested_cwd is None:
        return JUDGE_SYSTEM_PROMPT
    requested = Path(requested_cwd).expanduser().resolve()
    if requested == config.REPO_ROOT:
        return JUDGE_SYSTEM_PROMPT
    return f"""{JUDGE_SYSTEM_PROMPT.rstrip()}

The triggering job requested working directory {str(requested)!r}. The judge
remains rooted at {str(config.REPO_ROOT)!r}."""


def build_judge_graph(
    checkpointer: AsyncSqliteSaver,
    cwd: str | Path | None = None,
    subagent_service: SubagentService | None = None,
    experiment_service: ExperimentService | None = None,
) -> JudgeGraph:
    """Build the isolated experiment judge graph."""
    runtime_config = config.get_config()

    # Expose the project read-only while routing the plan namespace to a
    # dedicated writable backend. FilesystemBackend intentionally provides no
    # shell execution capability.
    backend = CompositeBackend(
        default=ReadOnlyFilesystemBackend(root_dir=config.REPO_ROOT, virtual_mode=True),
        routes={
            "/plans/": FilesystemBackend(root_dir=config.REPO_ROOT / "plans", virtual_mode=True),
        },
    )

    # Reuse service middleware for its query tools and lifecycle context, but
    # do not register mutation tools on the judge graph.
    model_config = runtime_config.judge_model or runtime_config.model
    model = _build_chat_model(model_config)
    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        DateTimeMiddleware(),
        EmptyModelResponseRetryMiddleware(max_retries=model_config.empty_response_retries),
        ModelRetryMiddleware(
            max_retries=runtime_config.agent.model_retry.max_retries,
            on_failure=runtime_config.agent.model_retry.on_failure,
            backoff_factor=runtime_config.agent.model_retry.backoff_factor,
            initial_delay=runtime_config.agent.model_retry.initial_delay,
            max_delay=runtime_config.agent.model_retry.max_delay,
            jitter=runtime_config.agent.model_retry.jitter,
        ),
        ToolCallLimitMiddleware(run_limit=runtime_config.agent.tool_call_limit),
    ]
    if experiment_service is not None:
        experiment_middleware = ExperimentMiddleware(experiment_service)
        experiment_middleware.tools = [
            tool for tool in experiment_middleware.tools if tool.name in _READ_ONLY_EXPERIMENT_TOOLS
        ]
        middleware.append(experiment_middleware)
    if subagent_service is not None:
        subagent_middleware = SubagentMiddleware(subagent_service)
        subagent_middleware.tools = [
            tool for tool in subagent_middleware.tools if tool.name in _READ_ONLY_SUBAGENT_TOOLS
        ]
        middleware.append(subagent_middleware)
    middleware.append(_JudgeToolBoundaryMiddleware())

    return create_deep_agent(
        model=model,
        tools=[],
        middleware=middleware,
        backend=backend,
        system_prompt=_judge_system_prompt(cwd),
        subagents=[],
        response_format=JudgeDecision,
        checkpointer=checkpointer,
        name="inventory_judge",
    )
