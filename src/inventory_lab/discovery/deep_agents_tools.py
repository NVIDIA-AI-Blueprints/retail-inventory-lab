"""Repo-owned Deep Agents custom tools for bounded discovery artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from inventory_lab.config.discovery import DeepAgentsToolConfig

from .artifacts import DiscoveryArtifactStore
from .constants import (
    CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_KEYS,
    mutation_surface_labels,
    validate_mutation_surface_contract,
)
from .models import (
    AgentRedactionStatus,
    AgentTraceRecord,
    DiscoveryContextPack,
    DiscoveryEvidencePack,
    MutationSurfaceEntry,
)
from .seed_visibility import find_seed_id_leaks

DeepAgentsToolPermission = Literal[
    "read_artifacts",
    "write_artifacts",
    "write_ideas",
    "write_selector_decisions",
    "write_prompts",
    "write_task_packets",
    "prepare_candidate_workspace",
    "write_candidate_outputs",
    "write_reviews",
    "schedule_evaluation",
    "write_analysis",
    "draft_promotion",
    "write_trace",
]

_CREDENTIAL_PATTERNS = (
    re.compile(
        r"(?i)\b(api[_-]?key|token|secret|password|credential)\s*[:=]\s*"
        r"['\"]?([A-Za-z0-9_./+=:-]{8,})"
    ),
    re.compile(r"(?i)\bauthorization\s*[:=]\s*bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
)
_PROTECTED_MUTATION_TARGET_RE = re.compile(
    r"(?i)\b(change|edit|modify|patch|rewrite|replace|delete|mutate)\b"
    r"\s+(?:(?:the|a|an|configured|repo[- ]owned|inventory[- ]lab|"
    r"discovery|production|final|held[- ]out|hidden|canonical|mdp|"
    r"target|existing|source|simulator|evaluator|baseline|graph|network|"
    r"scenario|semantic|semantics|logic|code|files?|configs?|configuration|"
    r"contract|rules?|function|metric|objective|pipeline|rollout|seed|"
    r"demand|lead[-_ ]?time|reward|cost|kpi)\s+){0,8}"
    r"\b(simulator|evaluator|baseline|source(?:\s+(?:code|tree|files?))?|"
    r"src/inventory_lab|configs/networks|demand|lead[-_ ]?time|reward|"
    r"cost|kpi|rollout|seed|graph(?:/config)?|transition|feasibility|"
    r"scoring|objective)\b"
)
_NEGATED_MUTATION_PREFIX_RE = re.compile(
    r"(?i)(?:\b(?:do\s+not|don't|must\s+not|should\s+not|may\s+not|"
    r"cannot|can't|never|without|not)\s+)$"
)
_CANDIDATE_LOCAL_IDEA_MUTATION_SURFACES = frozenset(CANDIDATE_LOCAL_MUTATION_SURFACE_OWNER_KEYS)
_RAW_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".7z")
_FORBIDDEN_PATH_MARKERS = (
    ".env",
    ".cursor/skills",
    "configs/discovery/seeds",
    "hidden_promotion",
    "hidden_stress",
)
_REDACTED_SEED = "[REDACTED_HIDDEN_SEED]"
_REDACTED_HIDDEN_PATH = "[REDACTED_HIDDEN_PATH]"


class DeepAgentsArtifactRef(BaseModel):
    """Explicit artifact reference passed through Deep Agents tools."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    artifact_kind: str
    path: str | None = None
    hash: str
    hash_basis: Literal["persisted_bytes", "canonical_json"] = "persisted_bytes"
    candidate_visible: bool = True

    @field_validator("artifact_id", "artifact_kind", "hash")
    @classmethod
    def text_fields_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("artifact reference text fields must not be empty")
        return value

    @field_validator("path")
    @classmethod
    def path_is_relative_when_present(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _relative_artifact_path(value)

    @model_validator(mode="after")
    def archive_fan_in_is_rejected(self) -> DeepAgentsArtifactRef:
        text = f"{self.artifact_id} {self.path or ''}".lower()
        if self.artifact_kind == "archive" or text.endswith(_RAW_ARCHIVE_SUFFIXES):
            raise ValueError("raw archive fan-in is denied")
        return self


class DeepAgentsToolInputBase(BaseModel):
    """Shared Deep Agents tool payload controls."""

    model_config = ConfigDict(extra="forbid")

    input_artifacts: list[DeepAgentsArtifactRef] = Field(default_factory=list)
    output_artifact_ids: list[str] = Field(default_factory=list)
    hidden_seed_ids_redacted: Literal[True] = True

    @field_validator("output_artifact_ids")
    @classmethod
    def output_ids_are_explicit(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip():
                raise ValueError("output artifact IDs must not be empty")
        return value


class DeepAgentsReadRedactedArtifactsInput(DeepAgentsToolInputBase):
    """Read artifact previews after redaction and hash validation."""

    preview_bytes: int = 4096

    @field_validator("preview_bytes")
    @classmethod
    def preview_bytes_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("preview_bytes must be positive")
        return value


class DeepAgentsRedactedArtifactsOutput(BaseModel):
    """Output from the read_redacted_artifacts tool."""

    model_config = ConfigDict(extra="forbid")

    artifact_summaries: list[dict[str, Any]]
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsWorkflowArtifactInput(DeepAgentsToolInputBase):
    """Generic foundation payload for writing workflow artifacts.

    Later phases specialize low-risk workflows into exact artifact writers. This
    foundation writer still enforces the shared safety checks and writes only
    bounded, schema-validated JSON artifacts.
    """

    output_artifact_id: str
    artifact_kind: str
    relative_path: str
    payload: dict[str, Any]
    input_artifact_hashes: dict[str, str]
    redaction_status: Literal["passed"] = "passed"

    @field_validator("output_artifact_id", "artifact_kind")
    @classmethod
    def text_fields_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("workflow artifact text fields must not be empty")
        return value

    @field_validator("relative_path")
    @classmethod
    def relative_path_is_safe(cls, value: str) -> str:
        return _relative_artifact_path(value)

    @field_validator("input_artifact_hashes")
    @classmethod
    def input_hashes_not_empty(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("input_artifact_hashes must not be empty")
        for key, item in value.items():
            _relative_artifact_path(key)
            if not item.strip():
                raise ValueError("input_artifact_hash values must not be empty")
        return value


class DeepAgentsWorkflowArtifactOutput(BaseModel):
    """Output after a bounded workflow artifact write."""

    model_config = ConfigDict(extra="forbid")

    output_artifact_id: str
    artifact_kind: str
    relative_path: str
    artifact_hash: str
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsSelectorDecisionInput(DeepAgentsToolInputBase):
    """Structured input for repo-owned selector decision materialization."""

    discovery_config_path: str
    context_pack_artifact_id: str = "context/context_pack.json"
    context_pack_hash: str
    idea_ids: list[str] = Field(default_factory=list)
    idea_budget: int = 4
    candidate_budget: int = 4
    combine: bool = True
    interactive: bool = False
    user_preference_tags: list[str] = Field(default_factory=list)
    created_at: str | None = None

    @field_validator("discovery_config_path", "context_pack_artifact_id", "context_pack_hash")
    @classmethod
    def text_fields_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("selector tool text fields must not be empty")
        return value

    @field_validator("context_pack_artifact_id")
    @classmethod
    def context_pack_path_is_relative(cls, value: str) -> str:
        return _relative_artifact_path(value)

    @field_validator("idea_budget", "candidate_budget")
    @classmethod
    def budgets_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("selector budgets must be positive")
        return value


class DeepAgentsSelectorDecisionOutput(BaseModel):
    """Output after the selector decision is written."""

    model_config = ConfigDict(extra="forbid")

    selector_decision_id: str
    selector_decision_path: str
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsPromptArtifactInput(DeepAgentsToolInputBase):
    """Structured input for repo-owned prompt artifact materialization."""

    discovery_config_path: str
    context_pack_artifact_id: str = "context/context_pack.json"
    context_pack_hash: str
    selector_decision_id: str | None = None
    baseline_pack: str | None = None

    @field_validator("discovery_config_path", "context_pack_artifact_id", "context_pack_hash")
    @classmethod
    def text_fields_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt tool text fields must not be empty")
        return value

    @field_validator("context_pack_artifact_id")
    @classmethod
    def context_pack_path_is_relative(cls, value: str) -> str:
        return _relative_artifact_path(value)


class DeepAgentsPromptArtifactOutput(BaseModel):
    """Output after prompt markdown and metadata artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    prompt_hash: str
    prompt_path: str
    prompt_metadata_path: str
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsTaskPacketInput(DeepAgentsPromptArtifactInput):
    """Structured input for repo-owned CodingTaskPacket materialization."""

    prompt_id: str | None = None
    prompt_hash: str | None = None
    created_at: str | None = None
    coding_agent_profile: str | None = None
    materialization_key: str | None = None

    @field_validator("prompt_id", "prompt_hash", "materialization_key")
    @classmethod
    def prompt_fields_not_empty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("task-packet prompt fields must not be empty")
        return value


class DeepAgentsTaskPacketOutput(BaseModel):
    """Output after the CodingTaskPacket artifact is written."""

    model_config = ConfigDict(extra="forbid")

    task_packet_id: str
    task_packet_hash: str
    prompt_hash: str
    task_packet_path: str
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsIdeaProposal(BaseModel):
    """Agent-authored idea content that is materialized into an IdeaRecord."""

    model_config = ConfigDict(extra="forbid")

    mechanism: str
    expected_kpi_impact: dict[str, Any]
    novelty_diversity_tag: str
    risk: str
    mutation_surface: list[str | MutationSurfaceEntry]
    evaluation_cost_estimate: dict[str, Any]
    state_features: list[str]
    action_mapping: str
    objective_kpi_hypothesis: dict[str, Any]
    evaluation_plan: list[str]
    prior_evidence_artifact_ids: list[str] = Field(default_factory=list)
    parent_idea_ids: list[str] = Field(default_factory=list)
    compatible_idea_ids: list[str] = Field(default_factory=list)
    conflicting_idea_ids: list[str] = Field(default_factory=list)
    ablation_requirements: list[str] = Field(default_factory=list)
    user_preference_tags: list[str] = Field(default_factory=list)
    selector_notes: str | None = None

    @field_validator("mechanism", "novelty_diversity_tag", "risk", "action_mapping")
    @classmethod
    def text_fields_are_not_empty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("idea proposal text fields must not be empty")
        return value

    @field_validator("mutation_surface")
    @classmethod
    def mutation_surface_contract_is_not_empty(
        cls,
        value: list[str | MutationSurfaceEntry],
    ) -> list[str | MutationSurfaceEntry]:
        if not value:
            raise ValueError("idea proposal lists must not be empty")
        for item in value:
            if isinstance(item, str) and not item.strip():
                raise ValueError("idea proposal list items must not be empty")
            if not isinstance(item, str):
                MutationSurfaceEntry.model_validate(item)
        return value

    @field_validator("state_features", "evaluation_plan")
    @classmethod
    def text_lists_are_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("idea proposal lists must not be empty")
        for item in value:
            if not item.strip():
                raise ValueError("idea proposal list items must not be empty")
        return value

    @field_validator("expected_kpi_impact", "evaluation_cost_estimate", "objective_kpi_hypothesis")
    @classmethod
    def mappings_not_empty(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("idea proposal mappings must not be empty")
        return value

    @model_validator(mode="after")
    def mutation_surfaces_are_candidate_local(self) -> DeepAgentsIdeaProposal:
        try:
            validate_mutation_surface_contract(
                self.mutation_surface,
                allowed_mutation_surface=_CANDIDATE_LOCAL_IDEA_MUTATION_SURFACES,
            )
        except ValueError as exc:
            raise ValueError(f"idea proposal uses {exc}") from exc
        return self


class DeepAgentsAnalysisReportProposal(BaseModel):
    """Agent-authored analysis prose folded into a repo-owned AnalysisReport."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    prose_summary: str
    mechanism_interpretation: str
    risk_wording: list[str] = Field(default_factory=list)

    @field_validator("candidate_id", "prose_summary", "mechanism_interpretation")
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("analysis report text fields must not be empty")
        return value

    @field_validator("risk_wording")
    @classmethod
    def risk_wording_items_are_not_empty(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip():
                raise ValueError("analysis risk wording must not be empty")
        return value


class DeepAgentsWriteIdeaRecordInput(DeepAgentsToolInputBase):
    """Structured Deep Agents input for repo-owned IdeaRecord materialization."""

    idea_records: list[DeepAgentsIdeaProposal] = Field(
        description=(
            "Strict idea proposals to materialize as IdeaRecord artifacts. Do not "
            "include repo-owned fields such as source, idea_id, created_at, "
            "status, or idea_hash."
        )
    )

    @field_validator("idea_records")
    @classmethod
    def idea_records_not_empty(
        cls,
        value: list[DeepAgentsIdeaProposal],
    ) -> list[DeepAgentsIdeaProposal]:
        if not value:
            raise ValueError("idea_records must not be empty")
        return value


class DeepAgentsWriteIdeaRecordOutput(BaseModel):
    """Structured output after Deep Agents idea artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    idea_ids: list[str]
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsAnalysisReportInput(DeepAgentsToolInputBase):
    """Structured Deep Agents input for repo-owned analysis artifacts."""

    analysis_report: DeepAgentsAnalysisReportProposal


class DeepAgentsAnalysisReportOutput(BaseModel):
    """Structured output after Deep Agents analysis artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    analysis_report_id: str
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


class DeepAgentsTraceWriteInput(DeepAgentsToolInputBase):
    """Structured trace write request from a Deep Agents workflow."""

    trace_record: AgentTraceRecord


class DeepAgentsTraceWriteOutput(BaseModel):
    """Output after writing a Deep Agents trace artifact."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    trace_path: str
    output_artifact_ids: list[str]
    redaction_status: AgentRedactionStatus = "passed"


@dataclass(frozen=True)
class DeepAgentsRegisteredTool:
    """Local declaration for a Deep Agents custom tool."""

    tool_name: str
    input_model: str
    output_model: str
    permissions: tuple[DeepAgentsToolPermission, ...]


REGISTERED_DEEP_AGENTS_TOOLS: dict[str, DeepAgentsRegisteredTool] = {
    "read_redacted_artifacts": DeepAgentsRegisteredTool(
        "read_redacted_artifacts",
        "DeepAgentsReadRedactedArtifactsInput",
        "DeepAgentsRedactedArtifactsOutput",
        ("read_artifacts",),
    ),
    "write_idea_record": DeepAgentsRegisteredTool(
        "write_idea_record",
        "DeepAgentsWriteIdeaRecordInput",
        "DeepAgentsWriteIdeaRecordOutput",
        ("write_artifacts", "write_ideas", "write_trace"),
    ),
    "select_hypotheses": DeepAgentsRegisteredTool(
        "select_hypotheses",
        "DeepAgentsSelectorDecisionInput",
        "DeepAgentsSelectorDecisionOutput",
        ("write_artifacts", "write_selector_decisions", "write_trace"),
    ),
    "write_prompt_artifact": DeepAgentsRegisteredTool(
        "write_prompt_artifact",
        "DeepAgentsPromptArtifactInput",
        "DeepAgentsPromptArtifactOutput",
        ("write_artifacts", "write_prompts", "write_trace"),
    ),
    "write_task_packet": DeepAgentsRegisteredTool(
        "write_task_packet",
        "DeepAgentsTaskPacketInput",
        "DeepAgentsTaskPacketOutput",
        ("write_artifacts", "write_task_packets", "write_trace"),
    ),
    "prepare_candidate_workspace": DeepAgentsRegisteredTool(
        "prepare_candidate_workspace",
        "DeepAgentsWorkflowArtifactInput",
        "DeepAgentsWorkflowArtifactOutput",
        ("read_artifacts", "write_artifacts", "prepare_candidate_workspace", "write_trace"),
    ),
    "write_candidate_outputs": DeepAgentsRegisteredTool(
        "write_candidate_outputs",
        "DeepAgentsWorkflowArtifactInput",
        "DeepAgentsWorkflowArtifactOutput",
        ("write_artifacts", "write_candidate_outputs", "write_trace"),
    ),
    "write_review_record": DeepAgentsRegisteredTool(
        "write_review_record",
        "DeepAgentsWorkflowArtifactInput",
        "DeepAgentsWorkflowArtifactOutput",
        ("write_artifacts", "write_reviews", "write_trace"),
    ),
    "schedule_evaluation_command": DeepAgentsRegisteredTool(
        "schedule_evaluation_command",
        "DeepAgentsWorkflowArtifactInput",
        "DeepAgentsWorkflowArtifactOutput",
        ("schedule_evaluation", "write_trace"),
    ),
    "write_analysis_report": DeepAgentsRegisteredTool(
        "write_analysis_report",
        "DeepAgentsAnalysisReportInput",
        "DeepAgentsAnalysisReportOutput",
        ("write_artifacts", "write_analysis", "write_trace"),
    ),
    "draft_promotion_package": DeepAgentsRegisteredTool(
        "draft_promotion_package",
        "DeepAgentsWorkflowArtifactInput",
        "DeepAgentsWorkflowArtifactOutput",
        ("write_artifacts", "draft_promotion", "write_trace"),
    ),
    "write_agent_trace": DeepAgentsRegisteredTool(
        "write_agent_trace",
        "DeepAgentsTraceWriteInput",
        "DeepAgentsTraceWriteOutput",
        ("write_trace",),
    ),
}


@dataclass(frozen=True)
class DeepAgentsToolContext:
    """Trusted runtime context for custom tool safety checks."""

    run_dir: Path
    known_artifact_ids: frozenset[str]
    allowed_output_artifact_ids: frozenset[str]
    hidden_seed_ids: tuple[int, ...]
    workflow_config_path: str
    backend_routes_hash: str
    permissions: tuple[str, ...]


def validate_deep_agents_tool_declaration(name: str, config: DeepAgentsToolConfig) -> None:
    """Fail if a workflow declares an unknown or under-permissioned tool."""
    try:
        registered = REGISTERED_DEEP_AGENTS_TOOLS[name]
    except KeyError as exc:
        raise ValueError(f"undeclared Deep Agents tool: {name}") from exc
    if (
        config.input_model != registered.input_model
        or config.output_model != registered.output_model
    ):
        raise ValueError(f"Deep Agents tool {name} uses an unexpected schema")
    missing_permissions = sorted(set(registered.permissions) - set(config.permissions))
    if missing_permissions:
        raise ValueError(f"Deep Agents tool {name} missing permissions: {missing_permissions}")


def read_redacted_artifacts(
    payload: DeepAgentsReadRedactedArtifactsInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsRedactedArtifactsOutput:
    """Read bounded artifact previews after validating IDs, hashes, and redaction."""
    request = DeepAgentsReadRedactedArtifactsInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="read_redacted_artifacts")
    summaries: list[dict[str, Any]] = []
    for artifact in request.input_artifacts:
        path_text = artifact.path or artifact.artifact_id
        path = _resolve_artifact_path(context.run_dir, path_text)
        actual_hash = artifact.hash
        if not path.exists():
            raise ValueError(f"Deep Agents input artifact is missing: {path_text}")
        if not path.is_file():
            raise ValueError(f"Deep Agents artifact is not a readable file: {path_text}")
        data = path.read_bytes()
        actual_hash = hashlib.sha256(data).hexdigest()
        if actual_hash != artifact.hash:
            raise ValueError(f"Deep Agents input artifact hash mismatch for {artifact.artifact_id}")
        content = data.decode("utf-8", errors="replace")
        preview = _redact_hidden_text(
            content[: request.preview_bytes],
            hidden_seed_ids=context.hidden_seed_ids,
        )
        summaries.append(
            {
                "artifact_id": _redact_hidden_text(
                    artifact.artifact_id,
                    hidden_seed_ids=context.hidden_seed_ids,
                ),
                "artifact_kind": artifact.artifact_kind,
                "path": _redact_hidden_text(path_text, hidden_seed_ids=context.hidden_seed_ids),
                "hash": actual_hash,
                "hash_basis": artifact.hash_basis,
                "candidate_visible": artifact.candidate_visible,
                "content_preview": preview,
                "content_truncated": len(content) > len(preview),
                "redacted": preview != content[: request.preview_bytes],
            }
        )
    output = DeepAgentsRedactedArtifactsOutput(
        artifact_summaries=summaries,
        output_artifact_ids=_declared_or_default_output_ids(
            request.output_artifact_ids,
            default_id="redacted_artifact_summary",
            context=context,
        ),
        redaction_status="passed",
    )
    return DeepAgentsRedactedArtifactsOutput.model_validate(output.model_dump(mode="json"))


def write_workflow_artifact(
    payload: DeepAgentsWorkflowArtifactInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
    tool_name: str,
) -> DeepAgentsWorkflowArtifactOutput:
    """Write a bounded JSON workflow artifact under the discovery run directory."""
    request = DeepAgentsWorkflowArtifactInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name=tool_name)
    if request.output_artifact_id not in context.allowed_output_artifact_ids:
        raise ValueError(f"unknown Deep Agents output artifact ID: {request.output_artifact_id}")
    _validate_payload_text(request.payload, context=context)
    output_path = _resolve_artifact_path(context.run_dir, request.relative_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(request.payload, sort_keys=True, indent=2)
    _validate_text_safety(data, context=context)
    output_path.write_text(data + "\n", encoding="utf-8")
    artifact_hash = hashlib.sha256((data + "\n").encode("utf-8")).hexdigest()
    output = DeepAgentsWorkflowArtifactOutput(
        output_artifact_id=request.output_artifact_id,
        artifact_kind=request.artifact_kind,
        relative_path=request.relative_path,
        artifact_hash=artifact_hash,
        output_artifact_ids=[request.output_artifact_id],
        redaction_status="passed",
    )
    return DeepAgentsWorkflowArtifactOutput.model_validate(output.model_dump(mode="json"))


def write_deep_agents_selector_decision(
    payload: DeepAgentsSelectorDecisionInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsSelectorDecisionOutput:
    """Materialize selector decisions through the repo-owned selector."""
    from .combination import plan_idea_combination, write_combination_plan
    from .evaluator import load_discovery_config
    from .ideas import IdeaCatalog
    from .selector import EvidenceBackedSelector, write_selector_decision

    request = DeepAgentsSelectorDecisionInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="select_hypotheses")
    context_pack = _validated_context_pack(request, context=context)
    discovery_config = load_discovery_config(Path(request.discovery_config_path))
    requested_ids = request.idea_ids or [entry.idea_id for entry in context_pack.idea_catalog]
    selected_ids = list(dict.fromkeys(requested_ids))[: request.idea_budget]
    if not selected_ids:
        raise ValueError("context pack contains no selectable idea IDs")
    catalog = IdeaCatalog(context.run_dir)
    ideas = catalog.records_for_ids(
        selected_ids,
        max_items=max(1, len(selected_ids)),
        budget=discovery_config.context_budgets.get("idea_catalog"),
    ).ideas
    preferences: dict[str, Any] = {"prefer_tags": list(request.user_preference_tags)}
    if request.interactive:
        preferences.update(
            {
                "interactive": True,
                "interactive_selected_idea_ids": [idea.idea_id for idea in ideas],
                "selection_source": "human_cli",
            }
        )
    selector = EvidenceBackedSelector(
        idea_budget=request.idea_budget,
        candidate_budget=request.candidate_budget,
    )
    decision = selector.select(
        ideas=ideas,
        input_artifact_ids=[request.context_pack_artifact_id],
        user_preferences=preferences,
        created_at=request.created_at,
    )
    if request.combine and len(ideas) >= 2:
        combination = plan_idea_combination(
            ideas,
            allowed_mutation_surface=discovery_config.candidate.mutation_scope,
            created_at=decision.created_at,
        )
        write_combination_plan(
            DiscoveryArtifactStore(context.run_dir),
            combination,
            hidden_seed_ids=context.hidden_seed_ids,
        )
        decision = selector.select(
            ideas=ideas,
            input_artifact_ids=[request.context_pack_artifact_id],
            user_preferences=preferences,
            combination_plan_id=combination.combination_plan_id,
            ablation_plan=combination.ablation_plan,
            created_at=decision.created_at,
        )
    path = write_selector_decision(
        DiscoveryArtifactStore(context.run_dir),
        decision,
        hidden_seed_ids=context.hidden_seed_ids,
    )
    output_artifact_ids = _declared_or_default_output_ids(
        request.output_artifact_ids,
        default_id="selector/latest",
        context=context,
    )
    return DeepAgentsSelectorDecisionOutput(
        selector_decision_id=decision.selector_decision_id,
        selector_decision_path=path.relative_to(context.run_dir).as_posix(),
        output_artifact_ids=output_artifact_ids,
        redaction_status="passed",
    )


def write_deep_agents_prompt_artifact(
    payload: DeepAgentsPromptArtifactInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsPromptArtifactOutput:
    """Materialize prompt artifacts through the repo-owned prompt builder."""
    from .selector import load_latest_selector_decision
    from .task_packets import write_prompt_for_selector_decision

    request = DeepAgentsPromptArtifactInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="write_prompt_artifact")
    _validated_context_pack(request, context=context)
    decision = _selector_decision_for_request(context.run_dir, request.selector_decision_id)
    bundle = write_prompt_for_selector_decision(
        Path(request.discovery_config_path),
        run_dir=context.run_dir,
        selector_decision=decision or load_latest_selector_decision(context.run_dir),
        baseline_pack_path=_optional_run_path(request.baseline_pack, context.run_dir),
    )
    output_artifact_ids = _declared_or_default_output_ids(
        request.output_artifact_ids,
        default_id="prompts/latest",
        context=context,
    )
    return DeepAgentsPromptArtifactOutput(
        prompt_id=bundle.prompt_id,
        prompt_hash=bundle.prompt_hash,
        prompt_path=bundle.prompt_path.relative_to(context.run_dir).as_posix(),
        prompt_metadata_path=bundle.prompt_metadata_path.relative_to(context.run_dir).as_posix(),
        output_artifact_ids=output_artifact_ids,
        redaction_status="passed",
    )


def write_deep_agents_task_packet(
    payload: DeepAgentsTaskPacketInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsTaskPacketOutput:
    """Materialize CodingTaskPacket artifacts through the repo-owned builder."""
    from .selector import load_latest_selector_decision
    from .task_packets import write_task_packet_for_existing_prompt

    request = DeepAgentsTaskPacketInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="write_task_packet")
    _validated_context_pack(request, context=context)
    decision = _selector_decision_for_request(context.run_dir, request.selector_decision_id)
    prompt_id, prompt_hash = _prompt_ref_for_request(
        context.run_dir,
        prompt_id=request.prompt_id,
        prompt_hash=request.prompt_hash,
    )
    packet, path = write_task_packet_for_existing_prompt(
        Path(request.discovery_config_path),
        run_dir=context.run_dir,
        prompt_id=prompt_id,
        prompt_hash=prompt_hash,
        selector_decision=decision or load_latest_selector_decision(context.run_dir),
        baseline_pack_path=_optional_run_path(request.baseline_pack, context.run_dir),
        created_at=request.created_at,
        coding_agent_profile=request.coding_agent_profile,
        materialization_key=request.materialization_key,
    )
    output_artifact_ids = _declared_or_default_output_ids(
        request.output_artifact_ids,
        default_id="task_packets/latest",
        context=context,
    )
    return DeepAgentsTaskPacketOutput(
        task_packet_id=packet.task_packet_id,
        task_packet_hash=packet.task_packet_hash,
        prompt_hash=packet.prompt_hash,
        task_packet_path=path.relative_to(context.run_dir).as_posix(),
        output_artifact_ids=output_artifact_ids,
        redaction_status="passed",
    )


def write_deep_agents_idea_records(
    payload: DeepAgentsWriteIdeaRecordInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsWriteIdeaRecordOutput:
    """Materialize Deep Agents idea proposals through repo-owned IdeaRecord writers."""
    from .ideas import create_idea_record, write_idea_records

    request = DeepAgentsWriteIdeaRecordInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="write_idea_record")
    input_artifact_ids = _artifact_source_ids(request.input_artifacts)
    source = _idea_source_from_artifacts(input_artifact_ids)
    ideas = []
    for proposal in request.idea_records:
        mutation_surface_contract = validate_mutation_surface_contract(
            proposal.mutation_surface,
            allowed_mutation_surface=_CANDIDATE_LOCAL_IDEA_MUTATION_SURFACES,
        )
        mutation_surface = mutation_surface_labels(proposal.mutation_surface)
        prior_evidence_artifact_ids = list(
            dict.fromkeys([*input_artifact_ids, *proposal.prior_evidence_artifact_ids])
        )
        ideas.append(
            create_idea_record(
                source=source,
                mechanism=proposal.mechanism,
                expected_kpi_impact=proposal.expected_kpi_impact,
                novelty_diversity_tag=proposal.novelty_diversity_tag,
                risk=proposal.risk,
                mutation_surface=mutation_surface,
                mutation_surface_contract=mutation_surface_contract,
                evaluation_cost_estimate=proposal.evaluation_cost_estimate,
                prior_evidence_artifact_ids=prior_evidence_artifact_ids,
                parent_idea_ids=proposal.parent_idea_ids,
                compatible_idea_ids=proposal.compatible_idea_ids,
                conflicting_idea_ids=proposal.conflicting_idea_ids,
                ablation_requirements=proposal.ablation_requirements,
                user_preference_tags=proposal.user_preference_tags,
                selector_notes=proposal.selector_notes,
                mdp_grounding={
                    "state_features": proposal.state_features,
                    "action_mapping": proposal.action_mapping,
                    "objective_kpi_hypothesis": proposal.objective_kpi_hypothesis,
                    "evaluation_plan": proposal.evaluation_plan,
                },
            )
        )
    write_idea_records(
        DiscoveryArtifactStore(context.run_dir),
        ideas,
        hidden_seed_ids=context.hidden_seed_ids,
    )
    output_artifact_ids = _declared_or_default_output_ids(
        request.output_artifact_ids,
        default_id="ideas/index.jsonl",
        context=context,
    )
    output = DeepAgentsWriteIdeaRecordOutput(
        idea_ids=[idea.idea_id for idea in ideas],
        output_artifact_ids=output_artifact_ids,
        redaction_status="passed",
    )
    return DeepAgentsWriteIdeaRecordOutput.model_validate(output.model_dump(mode="json"))


def write_deep_agents_analysis_report(
    payload: DeepAgentsAnalysisReportInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsAnalysisReportOutput:
    """Materialize Deep Agents analysis prose through repo-owned report writers."""
    from .analysis import (
        analysis_output_artifact_ids_for_candidate,
        write_agent_analysis_report_artifacts,
    )

    request = DeepAgentsAnalysisReportInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="write_analysis_report")
    proposal = request.analysis_report
    report = write_agent_analysis_report_artifacts(
        context.run_dir,
        candidate_id=proposal.candidate_id,
        prose_summary=proposal.prose_summary,
        mechanism_interpretation=proposal.mechanism_interpretation,
        risk_wording=proposal.risk_wording,
        hidden_seed_ids=context.hidden_seed_ids,
        analysis_evidence_pack_ref=_analysis_evidence_pack_ref_from_artifacts(
            request.input_artifacts,
            context=context,
        ),
    )
    output_artifact_ids = _declared_or_default_output_ids(
        request.output_artifact_ids,
        default_ids=analysis_output_artifact_ids_for_candidate(report.candidate_id),
        context=context,
    )
    output = DeepAgentsAnalysisReportOutput(
        analysis_report_id=report.analysis_report_id,
        output_artifact_ids=output_artifact_ids,
        redaction_status="passed",
    )
    return DeepAgentsAnalysisReportOutput.model_validate(output.model_dump(mode="json"))


def write_agent_trace(
    payload: DeepAgentsTraceWriteInput | Mapping[str, Any],
    *,
    context: DeepAgentsToolContext,
) -> DeepAgentsTraceWriteOutput:
    """Persist a validated AgentTraceRecord as a local trace artifact."""
    request = DeepAgentsTraceWriteInput.model_validate(payload)
    _validate_common_payload(request, context=context, tool_name="write_agent_trace")
    trace = AgentTraceRecord.model_validate(request.trace_record.model_dump(mode="json"))
    trace_dir = context.run_dir / "deep_agents" / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{trace.trace_id}.json"
    trace_path.write_text(trace.model_dump_json(indent=2) + "\n", encoding="utf-8")
    output = DeepAgentsTraceWriteOutput(
        trace_id=trace.trace_id,
        trace_path=trace_path.relative_to(context.run_dir).as_posix(),
        output_artifact_ids=[trace.trace_id],
        redaction_status="passed",
    )
    return DeepAgentsTraceWriteOutput.model_validate(output.model_dump(mode="json"))


def build_deep_agents_structured_tools(
    *,
    tool_configs: Mapping[str, DeepAgentsToolConfig],
    context: DeepAgentsToolContext,
) -> list[StructuredTool]:
    """Build LangChain structured tools backed by repo-owned validators."""
    tools: list[StructuredTool] = []
    for name, config in tool_configs.items():
        validate_deep_agents_tool_declaration(name, config)
        if name == "read_redacted_artifacts":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_read_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsReadRedactedArtifactsInput,
                )
            )
        elif name == "write_agent_trace":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_trace_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsTraceWriteInput,
                )
            )
        elif name == "write_idea_record":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_idea_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsWriteIdeaRecordInput,
                )
            )
        elif name == "write_analysis_report":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_analysis_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsAnalysisReportInput,
                )
            )
        elif name == "select_hypotheses":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_selector_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsSelectorDecisionInput,
                )
            )
        elif name == "write_prompt_artifact":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_prompt_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsPromptArtifactInput,
                )
            )
        elif name == "write_task_packet":
            tools.append(
                StructuredTool.from_function(
                    func=_bind_task_packet_tool(context),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsTaskPacketInput,
                )
            )
        else:
            tools.append(
                StructuredTool.from_function(
                    func=_bind_write_tool(context, name),
                    name=name,
                    description=config.description,
                    args_schema=DeepAgentsWorkflowArtifactInput,
                )
            )
    return tools


def create_agent_trace_record(
    *,
    trace_id: str,
    agent_role: str,
    model_profile: str | None,
    model_name: str | None,
    endpoint_class: str,
    workflow_config_path: str,
    graph_id: str | None,
    thread_id: str | None,
    run_id: str | None,
    tool_name: str,
    input_artifact_ids: Sequence[str],
    output_artifact_ids: Sequence[str],
    permissions: Sequence[str],
    backend_routes_hash: str,
    status: Literal["succeeded", "failed"],
    prompt_hash: str,
    response_hash: str,
    tool_payload: Mapping[str, Any],
    redaction_status: AgentRedactionStatus = "passed",
    telemetry: Mapping[str, Any] | None = None,
) -> AgentTraceRecord:
    """Create a native Deep Agents trace record with stable hashes."""
    completed_at = _now_iso() if status == "succeeded" else None
    tool_call_hash = _stable_hash(
        {
            "tool_name": tool_name,
            "input_artifact_ids": list(input_artifact_ids),
            "output_artifact_ids": list(output_artifact_ids),
            "tool_payload": dict(tool_payload),
            "status": status,
        }
    )
    return AgentTraceRecord(
        trace_id=trace_id,
        agent_runtime="deep_agents",
        agent_role=agent_role,
        model_profile=model_profile,
        model_name=model_name,
        endpoint_class=endpoint_class,
        workflow_config_path=workflow_config_path,
        graph_id=graph_id,
        thread_id=thread_id,
        run_id=run_id,
        tool_name=tool_name,
        input_artifact_ids=list(input_artifact_ids),
        output_artifact_ids=list(output_artifact_ids),
        permissions=list(permissions),
        backend_routes_hash=backend_routes_hash,
        status=status,
        started_at=_now_iso(),
        completed_at=completed_at,
        prompt_hash=prompt_hash,
        response_hash=response_hash,
        tool_call_hash=tool_call_hash,
        redaction_status=redaction_status,
        tool_calls=[
            {
                "tool_name": tool_name,
                "input_artifact_ids": list(input_artifact_ids),
                "output_artifact_ids": list(output_artifact_ids),
                "status": status,
                "tool_call_hash": tool_call_hash,
            }
        ],
        telemetry=dict(telemetry or {}),
        runtime_compatibility="native_deep_agents",
    )


def _bind_read_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return read_redacted_artifacts(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_trace_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_agent_trace(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_idea_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_deep_agents_idea_records(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_analysis_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_deep_agents_analysis_report(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_selector_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_deep_agents_selector_decision(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_prompt_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_deep_agents_prompt_artifact(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_task_packet_tool(context: DeepAgentsToolContext) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_deep_agents_task_packet(kwargs, context=context).model_dump(mode="json")

    return _tool


def _bind_write_tool(
    context: DeepAgentsToolContext,
    tool_name: str,
) -> Callable[..., dict[str, Any]]:
    def _tool(**kwargs: Any) -> dict[str, Any]:
        return write_workflow_artifact(
            kwargs,
            context=context,
            tool_name=tool_name,
        ).model_dump(mode="json")

    return _tool


def _artifact_source_ids(artifacts: Sequence[DeepAgentsArtifactRef]) -> list[str]:
    return [artifact.path or artifact.artifact_id for artifact in artifacts]


def _idea_source_from_artifacts(input_artifact_ids: list[str]) -> str:
    if not input_artifact_ids:
        raise ValueError("write_idea_record requires input artifacts to derive idea source")
    return "deep_agents:" + ",".join(input_artifact_ids)


def _declared_or_default_output_ids(
    declared_ids: Sequence[str],
    *,
    default_id: str | None = None,
    default_ids: Sequence[str] | None = None,
    context: DeepAgentsToolContext,
) -> list[str]:
    if (default_id is None) == (default_ids is None):
        raise ValueError("exactly one output artifact default form must be provided")
    defaults = [default_id] if default_id is not None else list(default_ids or [])
    output_ids = list(dict.fromkeys(declared_ids))
    if not output_ids:
        missing_defaults = [
            output_id
            for output_id in defaults
            if output_id not in context.allowed_output_artifact_ids
        ]
        if missing_defaults:
            raise ValueError(
                "Deep Agents tool did not declare output artifact ID: "
                f"{missing_defaults[0]}"
            )
        output_ids = list(dict.fromkeys(defaults))
    else:
        for output_id in defaults:
            if output_id in context.allowed_output_artifact_ids and output_id not in output_ids:
                output_ids.append(output_id)
    for output_id in output_ids:
        if output_id not in context.allowed_output_artifact_ids:
            raise ValueError(f"unknown Deep Agents output artifact ID: {output_id}")
    return output_ids


def _analysis_evidence_pack_ref_from_artifacts(
    artifacts: Sequence[DeepAgentsArtifactRef],
    *,
    context: DeepAgentsToolContext,
) -> dict[str, Any]:
    store = DiscoveryArtifactStore(context.run_dir)
    for artifact in artifacts:
        artifact_id = artifact.path or artifact.artifact_id
        if artifact.artifact_kind != "analysis_evidence_pack" and (
            not artifact_id or Path(artifact_id).name != "analysis_evidence_pack.json"
        ):
            continue
        pack = store.read_json(artifact_id, DiscoveryEvidencePack)
        return {
            "analysis_evidence_pack_artifact_id": artifact_id,
            "evidence_pack_id": pack.evidence_pack_id,
            "evidence_pack_hash": pack.evidence_pack_hash,
            "hash_basis": pack.hash_basis,
            "section_count": len(pack.sections),
            "budget_report": {
                key: value.model_dump(mode="json") for key, value in pack.budget_report.items()
            },
        }
    return {}


def _validated_context_pack(
    request: DeepAgentsSelectorDecisionInput | DeepAgentsPromptArtifactInput,
    *,
    context: DeepAgentsToolContext,
) -> DiscoveryContextPack:
    from .context_pack import assert_context_pack_redacted, validate_context_pack_hash

    input_artifact_ids = {artifact.artifact_id for artifact in request.input_artifacts}
    if request.context_pack_artifact_id not in context.known_artifact_ids:
        raise ValueError(
            f"unknown Deep Agents context pack input artifact ID: "
            f"{request.context_pack_artifact_id}"
        )
    if input_artifact_ids and request.context_pack_artifact_id not in input_artifact_ids:
        raise ValueError(
            "Deep Agents planning tools must not cite a conflicting input artifact list"
        )
    pack = DiscoveryArtifactStore(context.run_dir).read_json(
        request.context_pack_artifact_id,
        DiscoveryContextPack,
    )
    validate_context_pack_hash(pack)
    assert_context_pack_redacted(pack, hidden_seed_ids=context.hidden_seed_ids)
    if pack.context_pack_hash != request.context_pack_hash:
        raise ValueError("Deep Agents planning context_pack_hash does not match context pack")
    return pack


def _selector_decision_for_request(run_dir: Path, selector_decision_id: str | None):
    from .artifacts import read_json_artifact
    from .models import SelectorDecision

    if selector_decision_id is None:
        return None
    path = run_dir / "selector" / f"{selector_decision_id}.json"
    if not path.exists():
        raise ValueError(f"selector decision artifact is missing: {selector_decision_id}")
    return read_json_artifact(path, SelectorDecision)


def _prompt_ref_for_request(
    run_dir: Path,
    *,
    prompt_id: str | None,
    prompt_hash: str | None,
) -> tuple[str, str]:
    if prompt_id is not None and prompt_hash is not None:
        return prompt_id, prompt_hash
    if prompt_id is not None or prompt_hash is not None:
        raise ValueError("prompt_id and prompt_hash must be provided together")
    prompt_paths = sorted((run_dir / "prompts").glob("prompt_*.json"))
    if not prompt_paths:
        raise ValueError("task-packet tool requires a prior prompt artifact")
    prompt_metadata_path = max(
        prompt_paths,
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    metadata = json.loads(prompt_metadata_path.read_text(encoding="utf-8"))
    resolved_prompt_id = metadata.get("prompt_id")
    resolved_prompt_hash = metadata.get("prompt_hash")
    if not isinstance(resolved_prompt_id, str) or not resolved_prompt_id.strip():
        raise ValueError("latest prompt metadata is missing prompt_id")
    if not isinstance(resolved_prompt_hash, str) or not resolved_prompt_hash.strip():
        raise ValueError("latest prompt metadata is missing prompt_hash")
    return resolved_prompt_id, resolved_prompt_hash


def _optional_run_path(value: str | None, run_dir: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    run_parts = run_dir.parts
    if run_parts and path.parts[: len(run_parts)] == run_parts:
        return path
    try:
        path.resolve().relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return run_dir / path
    return path


def _safe_output_fragment(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._")
    return cleaned or "candidate"


def _validate_common_payload(
    request: DeepAgentsToolInputBase,
    *,
    context: DeepAgentsToolContext,
    tool_name: str,
) -> None:
    _validate_text_safety(tool_name, context=context)
    if not request.hidden_seed_ids_redacted:
        raise ValueError("Deep Agents tool payloads must mark hidden seed IDs redacted")
    for artifact in request.input_artifacts:
        if artifact.artifact_id not in context.known_artifact_ids:
            raise ValueError(f"unknown Deep Agents input artifact ID: {artifact.artifact_id}")
        if not artifact.hash.strip():
            raise ValueError(f"Deep Agents input artifact missing hash: {artifact.artifact_id}")
        _validate_text_safety(artifact.artifact_id, context=context)
        _validate_text_safety(artifact.path or artifact.artifact_id, context=context)
    for output_id in request.output_artifact_ids:
        if output_id not in context.allowed_output_artifact_ids:
            raise ValueError(f"unknown Deep Agents output artifact ID: {output_id}")
        _validate_text_safety(output_id, context=context)
    _validate_payload_text(request.model_dump(mode="json"), context=context)


def _validate_payload_text(value: Any, *, context: DeepAgentsToolContext) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_payload_text(key, context=context)
            _validate_payload_text(item, context=context)
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            _validate_payload_text(item, context=context)
        return
    if isinstance(value, (str, Path)):
        _validate_text_safety(str(value), context=context)


def _validate_text_safety(text: str, *, context: DeepAgentsToolContext) -> None:
    lowered = text.lower()
    if any(pattern.search(text) for pattern in _CREDENTIAL_PATTERNS):
        raise ValueError("credential-like content is denied")
    for marker in _FORBIDDEN_PATH_MARKERS:
        if marker in lowered:
            raise ValueError(f"forbidden Deep Agents path/content marker: {marker}")
    if (
        any(lowered.endswith(suffix) for suffix in _RAW_ARCHIVE_SUFFIXES)
        or "raw archive" in lowered
    ):
        raise ValueError("raw archive fan-in is denied")
    for match in _PROTECTED_MUTATION_TARGET_RE.finditer(text):
        if not _is_negated_mutation_reference(text, match):
            raise ValueError("simulator/evaluator/baseline/source mutation requests are denied")
    if find_seed_id_leaks(text, context.hidden_seed_ids):
        raise ValueError("hidden seed IDs are denied")
    parts = PurePosixPath(text.replace("\\", "/")).parts
    if ".." in parts or "~" in parts:
        raise ValueError("path traversal is denied")


def _is_negated_mutation_reference(text: str, match: re.Match[str]) -> bool:
    prefix = text[max(0, match.start() - 48) : match.start()]
    return bool(_NEGATED_MUTATION_PREFIX_RE.search(prefix))


def _relative_artifact_path(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("artifact paths must not be empty")
    path = PurePosixPath(cleaned.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or "~" in path.parts:
        raise ValueError("artifact paths must be relative and cannot contain traversal")
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _FORBIDDEN_PATH_MARKERS):
        raise ValueError("artifact path exposes forbidden seed, credential, skill, or source area")
    if lowered.endswith(_RAW_ARCHIVE_SUFFIXES):
        raise ValueError("raw archive fan-in is denied")
    return path.as_posix()


def _resolve_artifact_path(run_dir: Path, relative_path: str) -> Path:
    cleaned = _relative_artifact_path(relative_path)
    root = run_dir.resolve()
    path = (root / cleaned).resolve()
    path.relative_to(root)
    return path


def _redact_hidden_text(value: str, *, hidden_seed_ids: Iterable[int]) -> str:
    redacted = value
    for seed_id in hidden_seed_ids:
        redacted = redacted.replace(str(seed_id), _REDACTED_SEED)
    redacted = redacted.replace("hidden_promotion", _REDACTED_HIDDEN_PATH)
    redacted = redacted.replace("hidden_stress", _REDACTED_HIDDEN_PATH)
    return redacted


def _stable_hash(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


__all__ = [
    "REGISTERED_DEEP_AGENTS_TOOLS",
    "DeepAgentsArtifactRef",
    "DeepAgentsPromptArtifactInput",
    "DeepAgentsPromptArtifactOutput",
    "DeepAgentsReadRedactedArtifactsInput",
    "DeepAgentsRedactedArtifactsOutput",
    "DeepAgentsRegisteredTool",
    "DeepAgentsSelectorDecisionInput",
    "DeepAgentsSelectorDecisionOutput",
    "DeepAgentsTaskPacketInput",
    "DeepAgentsTaskPacketOutput",
    "DeepAgentsToolContext",
    "DeepAgentsToolInputBase",
    "DeepAgentsTraceWriteInput",
    "DeepAgentsTraceWriteOutput",
    "DeepAgentsWorkflowArtifactInput",
    "DeepAgentsWorkflowArtifactOutput",
    "build_deep_agents_structured_tools",
    "create_agent_trace_record",
    "read_redacted_artifacts",
    "validate_deep_agents_tool_declaration",
    "write_agent_trace",
    "write_deep_agents_prompt_artifact",
    "write_deep_agents_selector_decision",
    "write_deep_agents_task_packet",
    "write_workflow_artifact",
]
