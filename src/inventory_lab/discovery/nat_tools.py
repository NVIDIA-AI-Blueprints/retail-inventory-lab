"""Mandatory NAT workflow config and artifact tools for discovery.

The functions in this module are offline orchestration adapters. They read and
write discovery artifacts and NAT trace records, but they do not construct a
simulator, run rollouts, score candidates, or define inventory semantics.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeAlias

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .artifacts import DiscoveryArtifactStore, append_jsonl_artifact
from .constants import OPENCODE_REQUIRED_CODING_PROFILE, REQUIRED_REVIEW_AGENT_PROFILE
from .models import (
    NatEndpointClass,
    NatRedactionStatus,
    NatTraceRecord,
    NatTraceStatus,
    OpenCodeRunStatus,
)

NatTelemetryMode = Literal["metadata_only"]
NatStructuredOutputMode = Literal["guided_json", "json_schema"]
NatWorkflowPurpose = Literal[
    "base_models",
    "suggest",
    "plan_candidates",
    "implement_candidate",
    "analyze",
    "promote",
    "discovery_loop",
]
NatPermission = Literal[
    "read_artifacts",
    "write_artifacts",
    "write_trace",
    "write_ideas",
    "write_selector_decisions",
    "write_prompts",
    "write_task_packets",
    "write_opencode_manifests",
    "record_opencode_results",
    "write_reviews",
    "schedule_evaluation",
    "draft_promotion",
    "request_model",
]
NatFunctionModelName: TypeAlias = str

_REDACTED_SEED = "[REDACTED_HIDDEN_PROMOTION_SEED]"
_REDACTED_PATH = "[REDACTED_HIDDEN_PATH]"
NAT_HIDDEN_SEED_IDS_ENV = "INVENTORY_LAB_NAT_HIDDEN_SEED_IDS"
_FORBIDDEN_POLICY_LANGUAGE = (
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bmulti[-\s]?agent\b",
        r"\bagents?\b",
        r"\bagent\s+interactions?\b",
        r"\bcooperative\s+strateg(?:y|ies)\b",
        r"\bcoordination\b",
        r"\bbackorders?\b",
    )
)
_FORBIDDEN_POLICY_LANGUAGE = tuple(_FORBIDDEN_POLICY_LANGUAGE)


def _default_opencode_required_outputs() -> dict[str, str]:
    return {
        "candidate_module": "candidate.py",
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }


def _default_opencode_allowed_output_paths() -> list[str]:
    return [*_default_opencode_required_outputs().values(), "notes.md"]


def _default_opencode_validation_intent() -> dict[str, Any]:
    return {
        "review": "discover-review",
        "evaluation": "discover-evaluate",
        "authority": "repo_evaluator",
    }


class NatArtifactRef(BaseModel):
    """Explicit artifact reference passed between NAT workflow steps."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    artifact_kind: str
    path: str | None = None


class NatToolInputBase(BaseModel):
    """Common schema for inventory-lab NAT tool inputs."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_dir: str
    input_artifacts: list[NatArtifactRef] = Field(default_factory=list)
    output_artifact_ids: list[str] = Field(default_factory=list)
    hidden_seed_ids_redacted: bool = True


class NatReadRedactedArtifactsInput(NatToolInputBase):
    """Read-only artifact input with hidden seed redaction required."""

    max_chars: int = 1200


class NatRedactedArtifactsOutput(BaseModel):
    """Redacted summaries produced for agent-visible context."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    summaries: list[dict[str, Any]]
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatIdeaProposal(BaseModel):
    """LLM-authored idea content that is materialized into an IdeaRecord."""

    model_config = ConfigDict(extra="forbid")

    source: str | None = Field(
        default=None,
        description=(
            "Optional source note. Omit to let inventory-lab derive source from "
            "the redacted input artifact IDs."
        ),
    )
    mechanism: str = Field(
        description=(
            "Candidate-local inventory-control policy mechanism for approximating "
            "the optimal MDP policy. Use supply-chain terms such as nodes, edges, "
            "SKUs, inventory position, pipeline arrivals, demand, lead time, "
            "stockouts, shipments, service level, and cost. This must not redefine "
            "simulator transition, feasibility, cost, reward, KPI, graph, demand, "
            "or lead-time semantics."
        )
    )
    expected_kpi_impact: dict[str, Any] = Field(
        description=(
            "Hypothesized simulator KPI direction or rationale, not measured "
            "evaluator evidence. Tie the rationale to inventory-control metrics "
            "such as total cost, fill rate, service level, lost sales, inventory "
            "turns, working capital, runtime, or memory."
        )
    )
    novelty_diversity_tag: str = Field(
        description=(
            "Short diversity bucket such as centralized_mlp, decentralized_mlp, "
            "or gnn_policy."
        )
    )
    risk: str = Field(description="Short risk assessment for the proposed mechanism.")
    mutation_surface: list[str] = Field(
        description="Allowed candidate-local surfaces only, for example candidate_policy."
    )
    evaluation_cost_estimate: dict[str, Any] = Field(
        description="Expected validation cost, gate, or budget note for evaluating this idea."
    )
    state_features: list[str] = Field(
        description=(
            "Explicit MDP state or observation features the candidate policy will "
            "use, such as on-hand inventory I[n,k], pipeline inventory P[e,k,tau], "
            "time, demand summaries, lead-time summaries, node role, edge, or SKU features."
        )
    )
    action_mapping: str = Field(
        description=(
            "How the proposed policy maps those state features to nonnegative "
            "shipment requests a[e,k] over eligible edge-SKU pairs F with shape (B, |F|)."
        )
    )
    objective_kpi_hypothesis: dict[str, Any] = Field(
        description=(
            "Objective and KPI hypothesis for why this MDP policy idea should "
            "reduce expected simulator total cost or improve configured guardrails."
        )
    )
    evaluation_plan: list[str] = Field(
        description=(
            "Concrete simulator-backed validation steps, including baseline comparison "
            "and any ablations needed to prove the proposed MDP mechanism."
        )
    )
    prior_evidence_artifact_ids: list[str] = Field(default_factory=list)
    parent_idea_ids: list[str] = Field(default_factory=list)
    compatible_idea_ids: list[str] = Field(default_factory=list)
    conflicting_idea_ids: list[str] = Field(default_factory=list)
    ablation_requirements: list[str] = Field(default_factory=list)
    user_preference_tags: list[str] = Field(default_factory=list)
    selector_notes: str | None = None

    @field_validator("source", "mechanism", "novelty_diversity_tag", "risk", "action_mapping")
    @classmethod
    def text_fields_are_not_empty(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _reject_policy_domain_contamination(
            _non_empty(value, "NAT idea proposal text field"),
            "NAT idea proposal text field",
        )

    @field_validator("mutation_surface")
    @classmethod
    def mutation_surface_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("mutation_surface must not be empty")
        return [_non_empty(item, "mutation_surface item") for item in value]

    @field_validator("state_features", "evaluation_plan")
    @classmethod
    def mdp_text_lists_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("MDP grounding lists must not be empty")
        return [
            _reject_policy_domain_contamination(
                _non_empty(item, "MDP grounding list item"),
                "MDP grounding list item",
            )
            for item in value
        ]

    @field_validator("expected_kpi_impact", "evaluation_cost_estimate", "objective_kpi_hypothesis")
    @classmethod
    def mappings_not_empty(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("NAT idea proposal mappings must not be empty")
        _reject_policy_domain_contamination(value, "NAT idea proposal mapping")
        return value


class NatWriteIdeaRecordInput(NatToolInputBase):
    """Structured NAT input for writing idea artifacts."""

    idea_records: list[NatIdeaProposal] = Field(
        description=(
            "Strict idea proposals to materialize as IdeaRecord artifacts. Do not "
            "include repo-owned fields such as idea_id, created_at, status, or idea_hash."
        )
    )

    @field_validator("idea_records")
    @classmethod
    def idea_records_not_empty(cls, value: list[NatIdeaProposal]) -> list[NatIdeaProposal]:
        if not value:
            raise ValueError("idea_records must not be empty")
        return value


class NatWriteIdeaRecordOutput(BaseModel):
    """Structured NAT output after idea artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    idea_ids: list[str]
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatSelectorDecisionInput(NatToolInputBase):
    """Structured NAT input for selector decisions and related planning."""

    selector_decision: dict[str, Any]
    combination_plan: dict[str, Any] | None = None


class NatSelectorDecisionOutput(BaseModel):
    """Structured NAT output after selector artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    selector_decision_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatPromptArtifactInput(NatToolInputBase):
    """Structured NAT input for prompt artifacts."""

    prompt_id: str
    prompt_markdown: str
    prompt_metadata: dict[str, Any]


class NatPromptArtifactOutput(BaseModel):
    """Structured NAT output after prompt artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    prompt_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatTaskPacketInput(NatToolInputBase):
    """Structured NAT input for coding task packet artifacts."""

    task_packet: dict[str, Any]


class NatTaskPacketOutput(BaseModel):
    """Structured NAT output after task packets are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    task_packet_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatOpenCodeJobManifestInput(NatToolInputBase):
    """Structured NAT input for preparing an OpenCode job manifest."""

    timeout_sec: int = 300
    required_outputs: dict[str, str] = Field(
        default_factory=_default_opencode_required_outputs
    )
    allowed_output_paths: list[str] = Field(
        default_factory=_default_opencode_allowed_output_paths
    )
    validation_intent: dict[str, Any] = Field(
        default_factory=_default_opencode_validation_intent
    )
    manifest_artifact_id: str | None = None

    @field_validator("timeout_sec")
    @classmethod
    def timeout_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("timeout_sec must be positive")
        return value

    @field_validator("required_outputs")
    @classmethod
    def required_outputs_not_empty(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("required_outputs must not be empty")
        return {
            _non_empty(key, "required output key"): _artifact_path_text(path)
            for key, path in value.items()
        }

    @field_validator("allowed_output_paths")
    @classmethod
    def allowed_output_paths_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("allowed_output_paths must not be empty")
        return [_artifact_path_text(path) for path in value]

    @field_validator("validation_intent")
    @classmethod
    def validation_intent_not_empty(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("validation_intent must not be empty")
        return value

    @field_validator("manifest_artifact_id")
    @classmethod
    def manifest_path_is_relative(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _artifact_path_text(value)


class NatOpenCodeJobManifestOutput(BaseModel):
    """Structured NAT output after an OpenCode manifest is written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    manifest_id: str
    manifest_artifact_id: str
    task_packet_id: str
    coding_agent_profile: Literal[OPENCODE_REQUIRED_CODING_PROFILE] = (
        OPENCODE_REQUIRED_CODING_PROFILE
    )
    workspace_path: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatOpenCodeHarnessResultInput(NatToolInputBase):
    """Structured NAT input for recording a local OpenCode harness result."""

    manifest_artifact_id: str
    run_record_artifact_id: str
    output_summary_artifact_id: str | None = None
    candidate_artifact_dir: str | None = None
    result_artifact_id: str | None = None

    @field_validator(
        "manifest_artifact_id",
        "run_record_artifact_id",
        "output_summary_artifact_id",
        "candidate_artifact_dir",
        "result_artifact_id",
    )
    @classmethod
    def artifact_paths_are_relative(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _artifact_path_text(value)


class NatOpenCodeHarnessResultOutput(BaseModel):
    """Structured NAT output after a harness result is recorded."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_record_id: str
    manifest_id: str
    task_packet_id: str
    status: OpenCodeRunStatus
    result_artifact_id: str
    candidate_artifact_dir: str | None = None
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatReviewRecordInput(NatToolInputBase):
    """Structured NAT input for code review artifacts."""

    review_record: dict[str, Any]


class NatReviewRecordOutput(BaseModel):
    """Structured NAT output after review artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    review_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatEvaluationIntentInput(NatToolInputBase):
    """Structured NAT input for evaluation command intent artifacts."""

    command_intent: dict[str, Any]


class NatEvaluationIntentOutput(BaseModel):
    """Structured NAT output after evaluation command intent is recorded."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatAnalysisReportInput(NatToolInputBase):
    """Structured NAT input for analysis report artifacts."""

    analysis_report: dict[str, Any]


class NatAnalysisReportOutput(BaseModel):
    """Structured NAT output after analysis artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    analysis_report_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatPromotionDraftInput(NatToolInputBase):
    """Structured NAT input for promotion draft artifacts."""

    champion_review: dict[str, Any]
    champion_pr_markdown: str
    output_dir: str | None = None


class NatPromotionDraftOutput(BaseModel):
    """Structured NAT output after promotion draft artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    promotion_review_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatTraceWriteInput(NatToolInputBase):
    """Structured NAT input for writing a trace record."""

    trace_record: dict[str, Any]


class NatTraceWriteOutput(BaseModel):
    """Structured NAT output after trace records are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    trace_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


_NAT_MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    model.__name__: model
    for model in (
        NatReadRedactedArtifactsInput,
        NatRedactedArtifactsOutput,
        NatIdeaProposal,
        NatWriteIdeaRecordInput,
        NatWriteIdeaRecordOutput,
        NatSelectorDecisionInput,
        NatSelectorDecisionOutput,
        NatPromptArtifactInput,
        NatPromptArtifactOutput,
        NatTaskPacketInput,
        NatTaskPacketOutput,
        NatOpenCodeJobManifestInput,
        NatOpenCodeJobManifestOutput,
        NatOpenCodeHarnessResultInput,
        NatOpenCodeHarnessResultOutput,
        NatReviewRecordInput,
        NatReviewRecordOutput,
        NatEvaluationIntentInput,
        NatEvaluationIntentOutput,
        NatAnalysisReportInput,
        NatAnalysisReportOutput,
        NatPromotionDraftInput,
        NatPromotionDraftOutput,
        NatTraceWriteInput,
        NatTraceWriteOutput,
    )
}


@dataclass(frozen=True)
class NatRegisteredFunction:
    """Local declaration for a NAT-registered inventory-lab function/tool."""

    function_name: str
    input_model: NatFunctionModelName
    output_model: NatFunctionModelName
    permissions: tuple[NatPermission, ...]


_REGISTERED_NAT_FUNCTIONS: dict[str, NatRegisteredFunction] = {
    "read_redacted_artifacts": NatRegisteredFunction(
        "read_redacted_artifacts",
        "NatReadRedactedArtifactsInput",
        "NatRedactedArtifactsOutput",
        ("read_artifacts",),
    ),
    "write_idea_record": NatRegisteredFunction(
        "write_idea_record",
        "NatWriteIdeaRecordInput",
        "NatWriteIdeaRecordOutput",
        ("write_artifacts", "write_ideas", "write_trace"),
    ),
    "select_hypotheses": NatRegisteredFunction(
        "select_hypotheses",
        "NatSelectorDecisionInput",
        "NatSelectorDecisionOutput",
        ("write_artifacts", "write_selector_decisions", "write_trace"),
    ),
    "write_prompt_artifact": NatRegisteredFunction(
        "write_prompt_artifact",
        "NatPromptArtifactInput",
        "NatPromptArtifactOutput",
        ("write_artifacts", "write_prompts", "write_trace"),
    ),
    "write_task_packet": NatRegisteredFunction(
        "write_task_packet",
        "NatTaskPacketInput",
        "NatTaskPacketOutput",
        ("write_artifacts", "write_task_packets", "write_trace"),
    ),
    "prepare_opencode_job_manifest": NatRegisteredFunction(
        "prepare_opencode_job_manifest",
        "NatOpenCodeJobManifestInput",
        "NatOpenCodeJobManifestOutput",
        ("read_artifacts", "write_artifacts", "write_opencode_manifests", "write_trace"),
    ),
    "record_opencode_harness_result": NatRegisteredFunction(
        "record_opencode_harness_result",
        "NatOpenCodeHarnessResultInput",
        "NatOpenCodeHarnessResultOutput",
        ("read_artifacts", "write_artifacts", "record_opencode_results", "write_trace"),
    ),
    "write_review_record": NatRegisteredFunction(
        "write_review_record",
        "NatReviewRecordInput",
        "NatReviewRecordOutput",
        ("write_artifacts", "write_reviews", "write_trace"),
    ),
    "schedule_evaluation_command": NatRegisteredFunction(
        "schedule_evaluation_command",
        "NatEvaluationIntentInput",
        "NatEvaluationIntentOutput",
        ("schedule_evaluation", "write_trace"),
    ),
    "write_analysis_report": NatRegisteredFunction(
        "write_analysis_report",
        "NatAnalysisReportInput",
        "NatAnalysisReportOutput",
        ("write_artifacts", "write_trace"),
    ),
    "draft_promotion_package": NatRegisteredFunction(
        "draft_promotion_package",
        "NatPromotionDraftInput",
        "NatPromotionDraftOutput",
        ("write_artifacts", "draft_promotion", "write_trace"),
    ),
    "write_nat_trace": NatRegisteredFunction(
        "write_nat_trace",
        "NatTraceWriteInput",
        "NatTraceWriteOutput",
        ("write_trace",),
    ),
}


class NatModelProfile(BaseModel):
    """One NAT LLM profile sourced from config, never from hidden code paths."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    endpoint_class: NatEndpointClass
    endpoint_url: str | None = None
    credential_env: str | None = None
    timeout_sec: float = 60.0
    retries: int = 1
    temperature: float | None = None
    max_tokens: int | None = None
    structured_output: NatStructuredOutputMode = "json_schema"

    @field_validator("model_name")
    @classmethod
    def model_name_not_empty(cls, value: str) -> str:
        return _non_empty(value, "model_name")

    @field_validator("credential_env")
    @classmethod
    def credential_env_is_a_name(cls, value: str | None) -> str | None:
        if value is None:
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("credential_env must not be empty when set")
        lowered = cleaned.lower()
        if lowered.startswith(("sk-", "nvapi-")) or " " in cleaned or "=" in cleaned:
            raise ValueError("credential_env must name an environment variable, not a secret")
        return cleaned

    @field_validator("timeout_sec")
    @classmethod
    def timeout_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("timeout_sec must be positive")
        return value

    @field_validator("retries")
    @classmethod
    def retries_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("retries must be non-negative")
        return value

    @field_validator("temperature")
    @classmethod
    def temperature_positive_when_set(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("temperature must be positive when configured")
        return value

    @field_validator("max_tokens")
    @classmethod
    def max_tokens_positive_when_set(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("max_tokens must be positive when configured")
        return value

    @model_validator(mode="after")
    def structured_output_matches_endpoint(self) -> NatModelProfile:
        if (
            self.structured_output == "guided_json"
            and self.endpoint_class not in {"nvidia_inference_api", "nim"}
        ):
            raise ValueError(
                "guided_json structured_output requires nvidia_inference_api or nim"
            )
        return self


class NatFunctionConfig(BaseModel):
    """One artifact-bounded NAT function/tool declaration."""

    model_config = ConfigDict(extra="forbid")

    description: str
    permissions: list[NatPermission]
    input_model: NatFunctionModelName
    output_model: NatFunctionModelName
    input_artifact_kinds: list[str] = Field(default_factory=list)
    output_artifact_kinds: list[str] = Field(default_factory=list)

    @field_validator("description", "input_model", "output_model")
    @classmethod
    def description_not_empty(cls, value: str) -> str:
        return _non_empty(value, "NAT function text field")

    @field_validator("permissions")
    @classmethod
    def permissions_not_empty(cls, value: list[NatPermission]) -> list[NatPermission]:
        if not value:
            raise ValueError("function permissions must not be empty")
        return value


class NatWorkflowStep(BaseModel):
    """One step in a config-defined NAT workflow graph."""

    model_config = ConfigDict(extra="forbid")

    name: str
    agent_role: str
    function: str
    llm: str | None = None
    input_artifacts: list[str] = Field(default_factory=list)
    output_artifacts: list[str] = Field(default_factory=list)

    @field_validator("name", "agent_role", "function")
    @classmethod
    def text_fields_not_empty(cls, value: str) -> str:
        return _non_empty(value, "workflow step text field")


class NatWorkflowGraph(BaseModel):
    """Minimal workflow graph shape compatible with NAT-style YAML sections."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["model_profiles", "sequential", "loop"] = "sequential"
    steps: list[NatWorkflowStep] = Field(default_factory=list)


class NatWorkflowConfig(BaseModel):
    """Validated mandatory NAT workflow config for discovery agent commands."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str
    phase: int
    purpose: NatWorkflowPurpose
    required_agents: list[str] = Field(default_factory=list)
    llms: dict[str, NatModelProfile] = Field(default_factory=dict)
    functions: dict[str, NatFunctionConfig] = Field(default_factory=dict)
    workflow: NatWorkflowGraph
    input_artifacts: list[str] = Field(default_factory=list)
    output_artifacts: list[str] = Field(default_factory=list)
    trace_dir: Path = Path("nat/traces")
    telemetry_mode: NatTelemetryMode = "metadata_only"
    fail_closed: Literal[True] = True
    general: dict[str, Any] = Field(default_factory=dict)
    eval: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        return _non_empty(value, "name")

    @field_validator("trace_dir")
    @classmethod
    def trace_dir_relative(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("trace_dir must be a relative path without traversal")
        return value

    @model_validator(mode="after")
    def workflow_references_are_valid(self) -> NatWorkflowConfig:
        if self.phase <= 0:
            raise ValueError("NAT workflow phase must be positive")
        if self.purpose == "base_models":
            if self.workflow.steps:
                raise ValueError("base_models config must not declare workflow steps")
            return self
        if not self.functions:
            raise ValueError("workflow configs must declare at least one function")
        if not self.workflow.steps:
            raise ValueError("workflow configs must declare at least one workflow step")
        if not self.required_agents:
            raise ValueError("workflow configs must declare required_agents")
        validate_registered_nat_functions(self)
        for step in self.workflow.steps:
            if step.function not in self.functions:
                raise ValueError(f"workflow step references unknown function: {step.function}")
            if step.llm is not None and step.llm not in self.llms:
                raise ValueError(f"workflow step references unknown llm: {step.llm}")
            self._validate_profile_for_artifact_step(step)
        step_roles = {step.agent_role for step in self.workflow.steps}
        missing_agents = sorted(set(self.required_agents) - step_roles)
        if missing_agents:
            raise ValueError(f"workflow missing required agent role(s): {missing_agents}")
        if not self.input_artifacts:
            raise ValueError("workflow configs must declare input_artifacts")
        if "nat_trace" not in self.output_artifacts:
            raise ValueError("workflow output_artifacts must include nat_trace")
        return self

    def _validate_profile_for_artifact_step(self, step: NatWorkflowStep) -> None:
        if step.llm is None:
            return
        profile = self.llms[step.llm]
        if (
            step.function == "prepare_opencode_job_manifest"
            and profile.model_name != OPENCODE_REQUIRED_CODING_PROFILE
        ):
            raise ValueError(
                "OpenCode candidate implementation workflows require "
                f"model_name={OPENCODE_REQUIRED_CODING_PROFILE!r}"
            )
        if (
            step.function == "write_review_record"
            and profile.model_name != REQUIRED_REVIEW_AGENT_PROFILE
        ):
            raise ValueError(
                "agent-authored code-review workflows require "
                f"model_name={REQUIRED_REVIEW_AGENT_PROFILE!r}"
            )


def load_nat_workflow_config(path: Path) -> NatWorkflowConfig:
    """Read and validate a NAT workflow YAML file."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"NAT workflow config must be a YAML mapping: {path}")
    return NatWorkflowConfig.model_validate(raw)


def validate_nat_permissions(
    config: NatWorkflowConfig,
    required_permissions: Iterable[NatPermission],
) -> None:
    """Fail if the workflow does not grant every required permission."""
    granted: set[NatPermission] = set()
    for function_config in config.functions.values():
        granted.update(function_config.permissions)
    missing = sorted(set(required_permissions) - granted)
    if missing:
        raise ValueError(f"NAT workflow is missing required permission(s): {missing}")


def registered_nat_functions() -> dict[str, NatRegisteredFunction]:
    """Return the inventory-lab NAT function declarations."""
    return dict(_REGISTERED_NAT_FUNCTIONS)


def nat_function_model_registry() -> dict[str, type[BaseModel]]:
    """Return schema models available to inventory-lab NAT functions."""
    return dict(_NAT_MODEL_REGISTRY)


def validate_registered_nat_functions(config: NatWorkflowConfig) -> None:
    """Fail if a workflow binds to unregistered or unschematized functions."""
    for function_name, function_config in config.functions.items():
        registered = _REGISTERED_NAT_FUNCTIONS.get(function_name)
        if registered is None:
            raise ValueError(f"NAT workflow references unregistered function: {function_name}")
        if function_config.input_model not in _NAT_MODEL_REGISTRY:
            raise ValueError(
                f"NAT function {function_name} references unknown input model: "
                f"{function_config.input_model}"
            )
        if function_config.output_model not in _NAT_MODEL_REGISTRY:
            raise ValueError(
                f"NAT function {function_name} references unknown output model: "
                f"{function_config.output_model}"
            )
        if function_config.input_model != registered.input_model:
            raise ValueError(
                f"NAT function {function_name} input_model must be {registered.input_model}"
            )
        if function_config.output_model != registered.output_model:
            raise ValueError(
                f"NAT function {function_name} output_model must be {registered.output_model}"
            )
        missing_permissions = sorted(set(registered.permissions) - set(function_config.permissions))
        if missing_permissions:
            raise ValueError(
                f"NAT function {function_name} is missing registered permission(s): "
                f"{missing_permissions}"
            )


def read_redacted_artifacts(
    store: DiscoveryArtifactStore,
    artifact_paths: Sequence[str | Path],
    *,
    hidden_seed_ids: Iterable[int],
    max_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Read artifact previews with hidden promotion seed/path redaction."""
    summaries: list[dict[str, Any]] = []
    seed_tokens = [str(seed_id) for seed_id in hidden_seed_ids]
    for artifact_path in artifact_paths:
        path = store.path_for(artifact_path)
        text = path.read_text(encoding="utf-8")
        redacted_artifact_id = _redact_hidden_text(str(artifact_path), seed_tokens)
        redacted_path = _redact_hidden_text(str(path), seed_tokens)
        redacted_text = _redact_hidden_text(text, seed_tokens)
        summaries.append(
            {
                "artifact_id": redacted_artifact_id,
                "path": redacted_path,
                "redacted": (
                    redacted_artifact_id != str(artifact_path)
                    or redacted_path != str(path)
                    or redacted_text != text
                ),
                "content_preview": redacted_text[:max_chars],
            }
        )
    return summaries


def resolve_hidden_seed_ids_for_nat_payload(
    run_dir: Path,
    input_artifacts: Sequence[NatArtifactRef] = (),
) -> list[int]:
    """Resolve hidden promotion seeds from trusted NAT/runtime context.

    The IDs are used only for local redaction and seed-leak scans. They are not
    sourced from agent-authored text and are not returned to the NAT workflow.
    """
    env_seeds = _hidden_seed_ids_from_env()
    if env_seeds is not None:
        return env_seeds

    summary_seeds = _hidden_seed_ids_from_run_summary(run_dir)
    if summary_seeds:
        return summary_seeds

    resolved_config = run_dir / "resolved_discovery_config.json"
    resolved_seeds = _hidden_seed_ids_from_discovery_config_file(resolved_config)
    if resolved_seeds:
        return resolved_seeds

    return _hidden_seed_ids_from_input_artifacts(run_dir, input_artifacts)


def create_nat_trace_record(
    config: NatWorkflowConfig,
    *,
    workflow_config_path: Path,
    agent_role: str,
    function_name: str | None = None,
    input_artifact_ids: Sequence[str],
    output_artifact_ids: Sequence[str] = (),
    proposed_command_or_task: str,
    status: NatTraceStatus,
    timestamp: str | None = None,
    model_profile: str | None = None,
    endpoint_class: NatEndpointClass | None = None,
    permissions: Sequence[str] | None = None,
    prompt_hash: str | None = None,
    response_hash: str | None = None,
    redaction_status: NatRedactionStatus = "passed",
    telemetry: Mapping[str, Any] | None = None,
) -> NatTraceRecord:
    """Build a schema-validated NAT trace record from explicit inputs."""
    created_at = timestamp or datetime.now(UTC).isoformat()
    selected_model = model_profile or _first_model_name(config)
    selected_endpoint = endpoint_class or _first_endpoint_class(config)
    selected_function = function_name or _first_function_name(config)
    selected_permissions = list(permissions or _permissions_for_function(config, selected_function))
    hash_payload = {
        "agent_role": agent_role,
        "function_name": selected_function,
        "input_artifact_ids": list(input_artifact_ids),
        "output_artifact_ids": list(output_artifact_ids),
        "proposed_command_or_task": proposed_command_or_task,
        "status": status,
    }
    stable_trace_id = (
        f"nat_trace_{_compact_timestamp(created_at)}_{_stable_hash(hash_payload)[:12]}"
    )
    return NatTraceRecord(
        trace_id=stable_trace_id,
        agent_role=agent_role,
        model_profile=selected_model,
        endpoint_class=selected_endpoint,
        workflow_config_path=str(workflow_config_path),
        function_name=selected_function,
        input_artifact_ids=list(input_artifact_ids),
        output_artifact_ids=list(output_artifact_ids),
        proposed_command_or_task=proposed_command_or_task,
        permissions=selected_permissions,
        status=status,
        timestamp=created_at,
        prompt_hash=prompt_hash or _stable_hash({"prompt": hash_payload}),
        response_hash=response_hash or _stable_hash({"response": hash_payload}),
        redaction_status=redaction_status,
        telemetry=dict(telemetry or {}),
    )


def write_nat_trace_record(
    store: DiscoveryArtifactStore,
    config: NatWorkflowConfig,
    record: NatTraceRecord,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> Path:
    """Append one NAT trace record to the run-local trace log."""
    return append_jsonl_artifact(
        store.path_for(nat_trace_log_path(config)),
        record,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def nat_trace_log_path(config: NatWorkflowConfig) -> Path:
    """Return the store-relative JSONL trace log path for a workflow config."""
    return config.trace_dir / f"{config.name}.jsonl"


def _first_model_name(config: NatWorkflowConfig) -> str | None:
    if not config.llms:
        return None
    first_key = sorted(config.llms)[0]
    return config.llms[first_key].model_name


def _first_endpoint_class(config: NatWorkflowConfig) -> NatEndpointClass:
    if not config.llms:
        return "nat"
    first_key = sorted(config.llms)[0]
    return config.llms[first_key].endpoint_class


def _first_function_name(config: NatWorkflowConfig) -> str:
    if config.workflow.steps:
        return config.workflow.steps[0].function
    if config.functions:
        return sorted(config.functions)[0]
    return "nat_runtime"


def _all_permissions(config: NatWorkflowConfig) -> list[str]:
    granted: set[str] = set()
    for function_config in config.functions.values():
        granted.update(function_config.permissions)
    if not granted:
        granted.update({"read_artifacts", "write_trace"})
    return sorted(granted)


def _permissions_for_function(config: NatWorkflowConfig, function_name: str) -> list[str]:
    function_config = config.functions.get(function_name)
    if function_config is not None:
        return list(function_config.permissions)
    return _all_permissions(config)


def _stable_hash(payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _reject_policy_domain_contamination(value: Any, field_name: str) -> Any:
    if isinstance(value, str):
        for pattern in _FORBIDDEN_POLICY_LANGUAGE:
            if pattern.search(value):
                raise ValueError(
                    f"{field_name} must describe supported inventory-control MDP "
                    "policies, not agents, multi-agent coordination, or unsupported "
                    "backorder state"
                )
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            _reject_policy_domain_contamination(item, field_name)
    elif isinstance(value, Sequence) and not isinstance(value, str):
        for item in value:
            _reject_policy_domain_contamination(item, field_name)
    return value


def _compact_timestamp(value: str) -> str:
    return value.replace("-", "").replace(":", "").replace(".", "").replace("+", "Z")


def _redact_hidden_text(value: str, seed_tokens: Sequence[str]) -> str:
    redacted = value
    for token in seed_tokens:
        redacted = redacted.replace(token, _REDACTED_SEED)
    redacted = redacted.replace("hidden_promotion", _REDACTED_PATH)
    redacted = redacted.replace("hidden_stress", _REDACTED_PATH)
    return redacted


def _hidden_seed_ids_from_env() -> list[int] | None:
    raw = os.environ.get(NAT_HIDDEN_SEED_IDS_ENV)
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{NAT_HIDDEN_SEED_IDS_ENV} must be a JSON list") from exc
    if not isinstance(payload, list):
        raise ValueError(f"{NAT_HIDDEN_SEED_IDS_ENV} must be a JSON list")
    return _coerce_seed_ids(payload, NAT_HIDDEN_SEED_IDS_ENV)


def _hidden_seed_ids_from_run_summary(run_dir: Path) -> list[int]:
    summary = _load_json_mapping(run_dir / "run_summary.json")
    if summary is None:
        return []
    for key in ("discovery_config", "resolved_discovery_config"):
        config_path = summary.get(key)
        if isinstance(config_path, str):
            seeds = _hidden_seed_ids_from_discovery_config_file(Path(config_path))
            if seeds:
                return seeds
    return []


def _hidden_seed_ids_from_input_artifacts(
    run_dir: Path,
    input_artifacts: Sequence[NatArtifactRef],
) -> list[int]:
    for artifact in input_artifacts:
        if artifact.artifact_kind != "discovery_config":
            continue
        raw_path = artifact.path or artifact.artifact_id
        for path in _candidate_artifact_paths(run_dir, raw_path):
            seeds = _hidden_seed_ids_from_discovery_config_file(path)
            if seeds:
                return seeds
    return []


def _candidate_artifact_paths(run_dir: Path, raw_path: str) -> list[Path]:
    path = Path(raw_path)
    if path.is_absolute():
        return [path]
    candidates = [path, run_dir / path]
    return [candidate for candidate in candidates if candidate.exists()]


def _hidden_seed_ids_from_discovery_config_file(config_path: Path) -> list[int]:
    if not config_path.exists():
        return []
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return []
    seeds = raw.get("seeds")
    if not isinstance(seeds, Mapping):
        return []
    promotion_path = seeds.get("promotion")
    if not isinstance(promotion_path, str):
        return []
    promotion = Path(promotion_path)
    promotion_candidates = [promotion]
    if not promotion.is_absolute():
        promotion_candidates.append(config_path.parent / promotion)
    for candidate in promotion_candidates:
        seed_ids = _hidden_seed_ids_from_seed_bundle(candidate)
        if seed_ids:
            return seed_ids
    return []


def _hidden_seed_ids_from_seed_bundle(path: Path) -> list[int]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return []
    seed_ids = raw.get("seed_ids")
    if not isinstance(seed_ids, list):
        return []
    return _coerce_seed_ids(seed_ids, str(path))


def _load_json_mapping(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, Mapping) else None


def _coerce_seed_ids(seed_ids: Sequence[Any], source: str) -> list[int]:
    try:
        return [int(seed_id) for seed_id in seed_ids]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"hidden seed IDs from {source} must be integers") from exc


def _non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def _artifact_path_text(value: str) -> str:
    cleaned = _non_empty(value, "artifact path")
    path = Path(cleaned)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact paths must be relative and cannot contain traversal")
    return cleaned


__all__ = [
    "NAT_HIDDEN_SEED_IDS_ENV",
    "NatAnalysisReportInput",
    "NatAnalysisReportOutput",
    "NatArtifactRef",
    "NatEvaluationIntentInput",
    "NatEvaluationIntentOutput",
    "NatFunctionConfig",
    "NatFunctionModelName",
    "NatIdeaProposal",
    "NatModelProfile",
    "NatOpenCodeHarnessResultInput",
    "NatOpenCodeHarnessResultOutput",
    "NatOpenCodeJobManifestInput",
    "NatOpenCodeJobManifestOutput",
    "NatPermission",
    "NatPromotionDraftInput",
    "NatPromotionDraftOutput",
    "NatPromptArtifactInput",
    "NatPromptArtifactOutput",
    "NatReadRedactedArtifactsInput",
    "NatRedactedArtifactsOutput",
    "NatRegisteredFunction",
    "NatReviewRecordInput",
    "NatReviewRecordOutput",
    "NatSelectorDecisionInput",
    "NatSelectorDecisionOutput",
    "NatStructuredOutputMode",
    "NatTaskPacketInput",
    "NatTaskPacketOutput",
    "NatTelemetryMode",
    "NatToolInputBase",
    "NatTraceWriteInput",
    "NatTraceWriteOutput",
    "NatWorkflowConfig",
    "NatWorkflowGraph",
    "NatWorkflowPurpose",
    "NatWorkflowStep",
    "NatWriteIdeaRecordInput",
    "NatWriteIdeaRecordOutput",
    "create_nat_trace_record",
    "load_nat_workflow_config",
    "nat_function_model_registry",
    "nat_trace_log_path",
    "read_redacted_artifacts",
    "registered_nat_functions",
    "resolve_hidden_seed_ids_for_nat_payload",
    "validate_nat_permissions",
    "validate_registered_nat_functions",
    "write_nat_trace_record",
]
