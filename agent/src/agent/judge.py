"""Build the isolated DeepAgents judge for experiment progression decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from .. import config
from ..services.experiments import ExperimentService
from ..services.experiments.middleware import create_experiment_read_middleware
from ..services.experiments.models import ExperimentStatus
from ..services.subagents import SubagentService
from .backends import ReadOnlyFilesystemBackend
from .middleware import JudgeToolBoundaryMiddleware, create_core_middleware
from .model import build_chat_model
from .prompts import build_judge_system_prompt


def _validate_nonempty(value: str) -> str:
    """Reject empty judge response values without expanding the JSON schema."""
    if not value:
        raise ValueError("Value must not be empty.")
    return value


_NonEmptyString = Annotated[str, AfterValidator(_validate_nonempty)]


def _compact_judge_schema(value: object) -> None:
    """Remove annotations that add model latency without changing validation."""
    if isinstance(value, dict):
        value.pop("description", None)
        for child in value.values():
            _compact_judge_schema(child)
    elif isinstance(value, list):
        for child in value:
            _compact_judge_schema(child)


class _JudgeOutputModel(BaseModel):
    """Keep judge response schemas compact for OpenAI-compatible models."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_compact_judge_schema)


class UpdatePlanAction(_JudgeOutputModel):
    """Replace the experiment plan with reviewed Markdown."""

    action: Literal["update_plan"]
    markdown: _NonEmptyString


class DispatchResearchAction(_JudgeOutputModel):
    """Request another research step."""

    action: Literal["dispatch_research"]
    prompt: _NonEmptyString


class DispatchDevelopmentAction(_JudgeOutputModel):
    """Request another development or evaluation step."""

    action: Literal["dispatch_development"]
    prompt: _NonEmptyString
    thread_id: _NonEmptyString | None = None


class FinalizeAction(_JudgeOutputModel):
    """Finalize an experiment with its report and promoted KPIs."""

    action: Literal["finalize"]
    status: Literal[ExperimentStatus.SUCCESS, ExperimentStatus.FAIL]
    report_markdown: _NonEmptyString
    kpis: dict[str, float] | None = None


class BlockAction(_JudgeOutputModel):
    """Pause experiment progression until a human resolves the problem."""

    action: Literal["block"]
    message: _NonEmptyString


JudgeAction: TypeAlias = Annotated[
    UpdatePlanAction
    | DispatchResearchAction
    | DispatchDevelopmentAction
    | FinalizeAction
    | BlockAction,
    Field(discriminator="action"),
]


class JudgeDecision(_JudgeOutputModel):
    """Validated actions proposed for one completed subagent job."""

    completion_run_id: _NonEmptyString
    experiment_id: _NonEmptyString
    rationale: _NonEmptyString
    actions: list[JudgeAction] = Field(default_factory=list)


JudgeGraph = CompiledStateGraph[AgentState[JudgeDecision], None, InputAgentState, OutputAgentState[JudgeDecision]]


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

    # load configuration
    runtime_config = config.get_config()

    # load model and judge's read-only file system backend
    model_config = runtime_config.judge_model or runtime_config.model
    model = build_chat_model(model_config)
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

    # mutate the judge with read-only middleware
    middleware = create_core_middleware(project_root, model_config, runtime_config.agent)
    if experiment_service is not None and subagent_service is not None:
        middleware.extend(
            create_experiment_read_middleware(
                experiment_service,
                subagent_service,
            )
        )
    middleware.append(JudgeToolBoundaryMiddleware())

    # create the judge
    return create_deep_agent(
        model=model,
        tools=[],
        middleware=middleware,
        backend=backend,
        system_prompt=build_judge_system_prompt(
            project_root,
            runtime_config.subagents,
            cwd,
        ),
        subagents=[],
        response_format=JudgeDecision,
        checkpointer=checkpointer,
        name="inventory_judge",
    )
