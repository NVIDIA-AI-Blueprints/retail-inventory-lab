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
from deepagents.backends.protocol import EditResult, FileUploadResponse, WriteResult
from langchain.agents.middleware.types import AgentState, InputAgentState, OutputAgentState
from langchain.agents.structured_output import ProviderStrategy
from langgraph.graph.state import CompiledStateGraph
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from .. import config
from ..services.experiments import ExperimentService
from ..services.experiments.middleware import create_experiment_read_middleware
from ..services.experiments.models import ExperimentKPIs, ExperimentStatus
from ..services.subagents import SubagentService
from .middleware import JudgeToolBoundaryMiddleware, create_core_middleware
from .model import build_chat_model
from .prompts import build_judge_system_prompt


def _validate_nonempty(value: str) -> str:
    """Reject empty judge response values without expanding the JSON schema."""
    if not value:
        raise ValueError("Value must not be empty.")
    return value


_NonEmptyString = Annotated[str, AfterValidator(_validate_nonempty)]


class _JudgeOutputModel(BaseModel):
    """Require judge responses to match the declared schema exactly."""

    model_config = ConfigDict(extra="forbid")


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
    kpis: ExperimentKPIs | None = None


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


class JudgeResponse(_JudgeOutputModel):
    """Model-selected actions for one completed subagent job."""

    rationale: _NonEmptyString
    actions: list[JudgeAction] = Field(default_factory=list)


class JudgeDecision(JudgeResponse):
    """Persisted judge response bound to its trusted inbox identifiers."""

    completion_run_id: _NonEmptyString
    experiment_id: _NonEmptyString


JudgeGraph = CompiledStateGraph[AgentState[JudgeResponse], None, InputAgentState, OutputAgentState[JudgeResponse]]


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


def build_judge_graph(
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
    model_config = runtime_config.judge.model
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
    middleware = create_core_middleware(project_root, model_config, runtime_config.judge)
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
        response_format=ProviderStrategy(JudgeResponse),
        name="inventory_judge",
    )
