"""Build the isolated DeepAgents judge for experiment progression decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from langchain.agents.middleware import AgentMiddleware, ModelRetryMiddleware, ToolCallLimitMiddleware
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from .. import config
from ..services.experiments import ExperimentService
from ..services.experiments.middleware import ExperimentReadToolsMiddleware
from ..services.experiments.models import ExperimentKPIs, ExperimentStatus
from ..services.subagents import SubagentService
from ..services.subagents.middleware import SubagentReadToolsMiddleware
from .backends import ReadOnlyFilesystemBackend
from .middleware import DateTimeMiddleware, EmptyModelResponseRetryMiddleware, JudgeToolBoundaryMiddleware
from .model import build_chat_model
from .prompts import JUDGE_SYSTEM_PROMPT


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


class BlockAction(BaseModel):
    """Pause experiment progression until a human resolves the problem."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["block"]
    message: str = Field(min_length=1)


JudgeAction: TypeAlias = Annotated[
    UpdatePlanAction
    | DispatchResearchAction
    | DispatchDevelopmentAction
    | SetStatusAction
    | FinalizeAction
    | WaitAction
    | BlockAction,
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


def _judge_system_prompt(requested_cwd: str | Path | None) -> str:
    """Add filesystem namespace and differing invocation-directory context."""
    project_root = config.REPO_ROOT.resolve()
    plans_root = project_root / "plans"
    prompt = f"""{JUDGE_SYSTEM_PROMPT.rstrip()}

The project filesystem is mounted at {str(project_root)!r}. Use full absolute
paths when reading project files. The backend permits writes only within
{str(plans_root)!r}, but return plan changes as structured `update_plan` actions
rather than editing files directly."""
    if requested_cwd is None:
        return prompt
    requested = Path(requested_cwd).expanduser().resolve()
    if requested == project_root:
        return prompt
    return f"""{prompt}

The triggering job requested working directory {str(requested)!r}. The judge
remains rooted at {str(project_root)!r}."""


def build_judge_graph(
    checkpointer: AsyncSqliteSaver,
    cwd: str | Path | None = None,
    experiment_service: ExperimentService | None = None,
    subagent_service: SubagentService | None = None,
) -> JudgeGraph:
    """Build the isolated experiment judge graph."""
    # Keep the judge focused on one structured decision without DeepAgents'
    # ephemeral subagent or todo-list orchestration.
    register_harness_profile(
        "openai",
        HarnessProfile(
            excluded_middleware=frozenset({"TodoListMiddleware"}),
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )

    runtime_config = config.get_config()

    # Mount physical project paths directly in the judge namespace so paths
    # persisted by experiment and subagent services resolve without rewriting.
    project_root = config.REPO_ROOT.resolve()
    plans_root = project_root / "plans"
    read_only_backend = ReadOnlyFilesystemBackend(root_dir=project_root, virtual_mode=True)
    backend = CompositeBackend(
        default=read_only_backend,
        routes={
            f"{project_root}/": read_only_backend,
            f"{plans_root}/": FilesystemBackend(root_dir=plans_root, virtual_mode=True),
        },
    )

    # Give the judge read-only tools from each owning service.
    model_config = runtime_config.judge_model or runtime_config.model
    model = build_chat_model(model_config)
    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        DateTimeMiddleware(project_root),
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
    if experiment_service is not None and subagent_service is not None:
        middleware.extend(
            [
                ExperimentReadToolsMiddleware(experiment_service, subagent_service),
                SubagentReadToolsMiddleware(subagent_service),
            ]
        )
    middleware.append(JudgeToolBoundaryMiddleware())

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
