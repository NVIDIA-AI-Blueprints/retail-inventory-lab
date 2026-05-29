"""Discovery artifact models.

These models serialize evaluator and NAT-adjacent discovery artifacts. They are
provenance and orchestration records only; they do not define simulator
transition, reward, cost, feasibility, or KPI semantics.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .candidate_workspace_contract import CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS
from .constants import (
    OPENCODE_REQUIRED_CODING_PROFILE,
    REQUIRED_REVIEW_AGENT_PROFILE,
    RUNTIME_HOT_PATH_BUDGET_SOURCE,
    RUNTIME_HOT_PATH_CONTRACT_NAME,
    RUNTIME_NEUTRAL_CODING_PROFILE,
    SUPPORTED_CODING_AGENT_PROFILES,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_NAME,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_SOURCE,
    TS1_NEURAL_POLICY_REPRESENTATIONS,
)

FailureCategory = Literal[
    "static_check_failed",
    "import_failed",
    "invalid_interface",
    "shape_or_device_mismatch",
    "forbidden_side_effect",
    "hidden_seed_access",
    "future_randomness_leakage",
    "semantic_drift",
    "simulator_invariant_failed",
    "nan_or_inf",
    "hidden_cpu_sync",
    "timeout",
    "memory_budget_exceeded",
    "unreproducible_artifact",
]
FailureDiagnosticKind = Literal[
    "explicit_static_sync",
    "runtime_ratio",
    "mechanism_drift",
    "artifact_contract",
    "other",
]

DiscoveryScoreStatus = Literal["passed", "failed"]
GateStatus = Literal["passed", "failed", "skipped"]
TS2PassThroughResolverStatus = Literal["selected", "excluded"]
TS2PassThroughStatus = Literal["passed", "failed", "excluded"]
FinalReportClassification = Literal[
    "winner_found",
    "completed_no_winner",
    "completed_no_ts1_passers",
    "completed_no_ts2_passers",
    "blocked_environment",
    "blocked_artifact_contract",
]
ContractDiagnosticSeverity = Literal["info", "warning", "error", "fatal"]
ContractDiagnosticClassificationImpact = Literal[
    "none",
    "blocked_artifact_contract",
    "blocked_environment",
]
ContractCheckStatus = Literal["passed", "failed", "invalid", "error"]
PromotionPackageReportStatus = Literal[
    "ready",
    "blocked",
    "not_applicable",
    "not_attempted",
]
TS2PassThroughExclusionReason = Literal[
    "candidate_ref_missing",
    "candidate_ref_not_artifact_backed",
    "missing_candidate_record_artifact",
    "missing_score_artifact",
    "malformed_candidate_record_artifact",
    "malformed_score_artifact",
    "metadata_mismatch",
    "missing_ts1_baseline_comparison",
    "missing_training_artifact",
    "non_neural_candidate_metadata",
    "non_passing_ts1_score",
    "non_ts1_terminal_score",
    "agent_candidate_provenance_missing",
    "opencode_provenance_missing",
    "ts2_gate_not_configured",
    "ts2_gate_target_mismatch",
    "evaluation_exception",
]
CandidateStatus = Literal[
    "generated",
    "review_rejected",
    "static_failed",
    "valid_but_worse",
    "interesting_failure",
    "search_win",
    "validation_win",
    "stress_win",
    "promotion_candidate",
    "champion",
    "human_rejected",
    "human_accepted",
]
IdeaStatus = Literal["proposed", "selected", "rejected", "combined", "implemented", "archived"]
CatalogVisibility = Literal["active", "inactive"]
ContextHashBasis = Literal["persisted_bytes", "canonical_json"]
DiscoveryContextConsumer = Literal[
    "discover-suggest",
    "discover-plan-candidates",
    "discover-run-resume-planning",
    "discover-analyze",
    "human-review",
]
EvidenceSectionType = Literal[
    "elites",
    "diverse_alternatives",
    "near_misses",
    "failures",
    "recent_attempts",
    "analysis_findings",
    "custom",
]
ReviewRecordStatus = Literal["accepted", "rejected", "blocked", "needs_human_review"]
GateResultStatus = Literal["passed", "failed", "skipped", "blocked"]
SolutionStatus = CandidateStatus
NatEndpointClass = Literal[
    "disabled",
    "nvidia_inference_api",
    "nim",
    "openai_compatible",
    "nat",
]
NatTraceStatus = Literal["disabled", "fallback", "planned", "succeeded", "failed"]
NatRedactionStatus = Literal["passed", "failed", "not_scanned"]
AgentRuntimeName = Literal["nat_legacy", "deep_agents"]
AgentTraceStatus = Literal["disabled", "fallback", "planned", "succeeded", "failed"]
AgentTraceCompatibility = Literal["legacy_nat_adapter", "native_deep_agents"]
CandidateHarnessRuntime = Literal["opencode_legacy", "deep_agents"]
CodingAgentProfile = Literal[
    "candidate_implementation_agent",
    "openai/openai/gpt-5.5",
]
HumanDecision = Literal["accepted", "rejected"]
OpenCodeRunStatus = Literal["succeeded", "failed", "timeout", "rejected"]
RuntimeSyncPolicy = Literal["cpu_diagnostic", "cuda_required"]

_FORBIDDEN_ANALYSIS_KPI_KEYS = frozenset(
    {
        "accuracy",
        "edit_accuracy",
        "parameter_efficiency",
        "compute_overhead",
        "generic_compute_overhead",
    }
)
_BASELINE_NON_RANKING_GATE_KINDS = frozenset(
    {
        "static_scan",
        "toy_invariant_rollout",
        "baseline_smoke",
        "runtime_gpu_hot_path",
    }
)
_BASELINE_RANKING_GATE_KINDS = frozenset(
    {
        "ts1_search_ranking",
        "ts1_validation_ranking",
        "ts2_scaled_ranking",
        "held_out_promotion",
        "champion_bakeoff",
    }
)
_DIAGNOSTIC_CREDENTIAL_PATTERNS = (
    re.compile(
        r"(?i)\b(api[_-]?key|token|secret|password|credential)\s*[:=]\s*"
        r"['\"]?([A-Za-z0-9_./+=:-]{8,})"
    ),
    re.compile(r"(?i)\bauthorization\s*[:=]\s*bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)
_DIAGNOSTIC_HIDDEN_PATH_PATTERN = re.compile(
    r"(?i)\b(hidden_(?:promotion|stress))[/\\][^\s,'\"`)}\]]+"
)
_DIAGNOSTIC_HIDDEN_MARKER_PATTERN = re.compile(r"(?i)\bhidden_(?:promotion|stress)[A-Za-z0-9_.-]*")
_DIAGNOSTIC_REPO_SKILL_PATH_PATTERN = re.compile(r"(?:\./)?\.cursor/skills/[^\s,'\"`)}\]]+")
_DIAGNOSTIC_CREDENTIAL_TOKEN = "[REDACTED_CREDENTIAL]"
_DIAGNOSTIC_HIDDEN_DETAIL_TOKEN = "[REDACTED_HIDDEN_DETAIL]"
_DIAGNOSTIC_HIDDEN_SEED_TOKEN = "[REDACTED_HIDDEN_SEED]"
_DIAGNOSTIC_REPO_SKILL_TOKEN = "[REDACTED_REPO_LOCAL_SKILL_PATH]"


def _non_empty_text(value: str) -> str:
    if not value.strip():
        raise ValueError("text fields must not be empty")
    return value


def _non_empty_string_map(value: dict[str, str], field_name: str) -> None:
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    for key, item in value.items():
        _non_empty_text(key)
        _non_empty_text(item)


def _non_empty_string_list(value: list[str], field_name: str) -> None:
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    for item in value:
        _non_empty_text(item)


def _relative_artifact_path(value: str, field_name: str) -> None:
    _non_empty_text(value)
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field_name} must be a relative artifact path")


def _redact_diagnostic_text(value: str, hidden_seed_ids: list[int] | None = None) -> str:
    redacted = str(value)
    for pattern in _DIAGNOSTIC_CREDENTIAL_PATTERNS:
        redacted = pattern.sub(_DIAGNOSTIC_CREDENTIAL_TOKEN, redacted)
    redacted = _DIAGNOSTIC_HIDDEN_PATH_PATTERN.sub(
        lambda match: f"{match.group(1)}/{_DIAGNOSTIC_HIDDEN_DETAIL_TOKEN}",
        redacted,
    )
    redacted = _DIAGNOSTIC_HIDDEN_MARKER_PATTERN.sub(
        _DIAGNOSTIC_HIDDEN_DETAIL_TOKEN,
        redacted,
    )
    redacted = _DIAGNOSTIC_REPO_SKILL_PATH_PATTERN.sub(
        _DIAGNOSTIC_REPO_SKILL_TOKEN,
        redacted,
    )
    for seed_id in hidden_seed_ids or []:
        redacted = redacted.replace(str(seed_id), _DIAGNOSTIC_HIDDEN_SEED_TOKEN)
    return redacted


def _redact_diagnostic_payload(
    value: Any,
    hidden_seed_ids: list[int] | None = None,
) -> Any:
    if isinstance(value, dict):
        return {
            _redact_diagnostic_payload(key, hidden_seed_ids): _redact_diagnostic_payload(
                item,
                hidden_seed_ids,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_diagnostic_payload(item, hidden_seed_ids) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_diagnostic_payload(item, hidden_seed_ids) for item in value)
    if isinstance(value, str):
        return _redact_diagnostic_text(value, hidden_seed_ids)
    return value


def redact_contract_diagnostic_text(
    value: str,
    *,
    hidden_seed_ids: list[int] | None = None,
) -> str:
    """Redact high-risk values from a diagnostic text fragment."""
    return _redact_diagnostic_text(value, hidden_seed_ids)


def _redact_diagnostic_value(value: str | None) -> str | None:
    if value is None:
        return None
    return _redact_diagnostic_text(value)


def _assert_inventory_kpi_domain_keys(value: Any, field_name: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).strip().lower().replace("-", "_").replace(" ", "_")
            if normalized in _FORBIDDEN_ANALYSIS_KPI_KEYS:
                raise ValueError(
                    f"{field_name} contains wrong-domain KPI key {key!r}; analysis "
                    "KPIs must come from inventory simulator metrics such as "
                    "mean_total_cost, fill_rate, service_level, lost_sales, "
                    "inventory_turns, working_capital, runtime, memory, var_95, or cvar_95"
                )
            if key == "primary_metric" and isinstance(item, str):
                primary = item.strip().lower().replace("-", "_").replace(" ", "_")
                if primary in _FORBIDDEN_ANALYSIS_KPI_KEYS:
                    raise ValueError(
                        f"{field_name} contains wrong-domain primary_metric {item!r}; "
                        "analysis KPIs must come from inventory simulator metrics"
                    )
            _assert_inventory_kpi_domain_keys(item, field_name)
    elif isinstance(value, list):
        for item in value:
            _assert_inventory_kpi_domain_keys(item, field_name)


def _baseline_gate_name(evaluation_budget: dict[str, Any]) -> str:
    value = evaluation_budget.get("gate_name") or evaluation_budget.get("gate") or ""
    return str(value).strip() or "baseline_smoke"


def _baseline_gate_kind(evaluation_budget: dict[str, Any], gate_name: str) -> str:
    value = evaluation_budget.get("gate_kind") or gate_name
    return str(value).strip()


def _baseline_ranking_eligible(gate_kind: str) -> bool:
    return gate_kind in _BASELINE_RANKING_GATE_KINDS


def _baseline_context_role(gate_kind: str) -> str:
    if gate_kind == "baseline_smoke":
        return "non_ranking_smoke_wiring_evidence"
    if gate_kind == "ts1_search_ranking":
        return "ts1_search_ranking_baseline_context"
    if gate_kind == "ts1_validation_ranking":
        return "ts1_validation_baseline_context"
    if gate_kind == "ts2_scaled_ranking":
        return "ts2_scaled_stress_baseline_context"
    if gate_kind in {"held_out_promotion", "champion_bakeoff"}:
        return "hidden_promotion_review_baseline_context"
    return "non_ranking_gate_diagnostic_context"


def _baseline_purpose(gate_kind: str, scenario: str) -> str:
    if gate_kind == "baseline_smoke":
        return (
            "Cheap non-ranking baseline wiring evidence for smoke diagnostics; "
            "not sufficient for TS1 ranking or promotion readiness."
        )
    if gate_kind == "ts1_search_ranking":
        return (
            f"Seed-redacted {scenario} search baseline evidence for ranking-eligible "
            "TS1 planning context."
        )
    if gate_kind == "ts1_validation_ranking":
        return (
            f"Seed-redacted {scenario} validation baseline evidence for "
            "candidate-visible ranking checks."
        )
    if gate_kind == "ts2_scaled_ranking":
        return "Scaled TS2 finalist stress baseline context for explicit stress claims."
    if gate_kind in {"held_out_promotion", "champion_bakeoff"}:
        return (
            "Hidden held-out promotion baseline context for deterministic human-review "
            "packages; not candidate-visible planning context."
        )
    return "Non-ranking baseline diagnostic context for evaluator gate triage."


class GateResult(BaseModel):
    """One evaluator gate status for score JSON."""

    model_config = ConfigDict(extra="forbid")

    name: str
    runtime_sec: float
    peak_memory_bytes: int
    status: GateStatus
    details: dict[str, Any] = Field(default_factory=dict)


class BaselineComparison(BaseModel):
    """Candidate-vs-baseline comparison under one gate."""

    model_config = ConfigDict(extra="forbid")

    baseline_id: str
    delta_mean_total_cost: float
    percent_delta_mean_total_cost: float
    common_random_numbers: bool
    reason: str | None = None


class DiscoveryScore(BaseModel):
    """Minimum evaluator score JSON for the discovery cascade."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    candidate_id: str
    status: DiscoveryScoreStatus
    primary_metric: Literal["mean_total_cost"] = "mean_total_cost"
    metrics: dict[str, float] = Field(default_factory=dict)
    baseline_comparisons: list[BaselineComparison] = Field(default_factory=list)
    seed_split: str
    scenario: str
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    runtime_sec: float
    peak_memory_bytes: int
    gates: list[GateResult] = Field(default_factory=list)
    hardware: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)


class CandidateLineage(BaseModel):
    """Minimal candidate lineage for reproducibility."""

    model_config = ConfigDict(extra="forbid")

    parent_ids: list[str] = Field(default_factory=list)
    mutation_kind: str = "seed"
    idea_ids: list[str] = Field(default_factory=list)
    selector_decision_id: str | None = None
    combination_plan_id: str | None = None
    ablation_arm_id: str | None = None


class CandidateHashes(BaseModel):
    """Stable hashes for candidate and resolved config inputs."""

    model_config = ConfigDict(extra="forbid")

    candidate_code: str
    candidate_config: str
    resolved_config: str


class CandidateBudgets(BaseModel):
    """Budget fields retained in the candidate record."""

    model_config = ConfigDict(extra="forbid")

    timeout_sec: int
    memory_bytes: int
    device: str | None = None


class CandidateGateBudget(BaseModel):
    """Candidate-visible budget for one evaluator gate contract."""

    model_config = ConfigDict(extra="forbid")

    gate_name: str
    gate_kind: str
    seed_split: str
    timeout_sec: int
    memory_bytes: int
    device: str | None = None
    device_source: str | None = None


class RuntimeHotPathContract(BaseModel):
    """Candidate-visible runtime hot-path budget sourced from ``DiscoveryConfig``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    contract_name: Literal["runtime_gpu_hot_path"] = RUNTIME_HOT_PATH_CONTRACT_NAME
    budget_source: Literal["validated DiscoveryConfig.runtime_gpu_hot_path.budget"] = (
        RUNTIME_HOT_PATH_BUDGET_SOURCE
    )
    gate_name: str
    gate_kind: Literal["runtime_gpu_hot_path"]
    seed_split: str
    timeout_sec: int
    memory_bytes: int
    device: str | None = None
    device_source: Literal["experiment_compute"] | None = None
    num_envs: int | None = None
    episode_horizon: int | None = None
    max_act_time_ratio: float
    act_timing_warmup: int
    act_timing_repeats: int
    runtime_sync_policy: RuntimeSyncPolicy
    ratio_budget_metric: Literal["candidate_to_baseline_ratio"] = "candidate_to_baseline_ratio"
    timing_source: Literal["cuda_event_or_cpu_perf_counter"] = "cuda_event_or_cpu_perf_counter"
    cuda_timing_source: Literal["cuda_event"] = "cuda_event"
    cpu_timing_source: Literal["cpu_perf_counter"] = "cpu_perf_counter"
    cuda_runtime_category: Literal["cuda_runtime_sync_probe"] = "cuda_runtime_sync_probe"
    cpu_runtime_category: Literal["cpu_runtime_diagnostic"] = "cpu_runtime_diagnostic"
    gpu_synchronization_evidence_required: Literal[True] = True
    cpu_timing_is_diagnostic_only: Literal[True] = True
    gpu_claim_requires_cuda_event: Literal[True] = True
    enforced_failure_category: Literal["hidden_cpu_sync"] = "hidden_cpu_sync"

    @model_validator(mode="after")
    def budget_fields_are_explicit(self) -> RuntimeHotPathContract:
        for value in (self.budget_source, self.gate_name, self.gate_kind, self.seed_split):
            _non_empty_text(value)
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        if self.max_act_time_ratio <= 0:
            raise ValueError("max_act_time_ratio must be positive")
        if self.act_timing_warmup <= 0 or self.act_timing_repeats <= 0:
            raise ValueError("act timing iteration counts must be positive")
        if self.device is None and self.device_source is None:
            raise ValueError("runtime hot-path contract requires device or device_source")
        if self.device is not None and self.device_source is not None:
            raise ValueError("runtime hot-path contract must not set both device fields")
        return self


class FailureContextRedaction(BaseModel):
    """Redaction flags attached to repair-facing failure contexts."""

    model_config = ConfigDict(extra="forbid")

    hidden_seed_ids_absent: Literal[True] = True
    hidden_stress_details_absent: Literal[True] = True
    credentials_absent: Literal[True] = True
    repo_local_skill_bodies_absent: Literal[True] = True
    generated_artifact_dumps_absent: Literal[True] = True


class FailureRepairContext(BaseModel):
    """Redacted context that lets maintainers route repeated discovery failures."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    failure_category: FailureCategory
    diagnostic_kind: FailureDiagnosticKind
    gate_name: str | None = None
    gate_kind: str | None = None
    candidate_latency_ms: float | None = None
    baseline_latency_ms: float | None = None
    candidate_to_baseline_ratio: float | None = None
    max_act_time_ratio: float | None = None
    timing_source: str | None = None
    device: str | None = None
    runtime_sync_policy: RuntimeSyncPolicy | str | None = None
    runtime_category: str | None = None
    gpu_synchronization_evidence: bool | None = None
    synchronization_evidence: dict[str, Any] = Field(default_factory=dict)
    candidate_source_path: str | None = None
    owning_contract: str
    mechanism_review: dict[str, Any] = Field(default_factory=dict)
    artifact_contract: dict[str, Any] = Field(default_factory=dict)
    redaction: FailureContextRedaction = Field(default_factory=FailureContextRedaction)

    @field_validator(
        "gate_name",
        "gate_kind",
        "timing_source",
        "device",
        "runtime_sync_policy",
        "runtime_category",
        "candidate_source_path",
        "owning_contract",
        mode="before",
    )
    @classmethod
    def context_text_is_redacted(cls, value: str | None) -> str | None:
        return _redact_diagnostic_value(value)

    @field_validator(
        "synchronization_evidence",
        "mechanism_review",
        "artifact_contract",
        mode="before",
    )
    @classmethod
    def context_payload_is_redacted(cls, value: Any) -> Any:
        return _redact_diagnostic_payload(value)

    @model_validator(mode="after")
    def required_context_fields_are_valid(self) -> FailureRepairContext:
        _non_empty_text(self.owning_contract)
        for field_name in (
            "candidate_latency_ms",
            "baseline_latency_ms",
            "candidate_to_baseline_ratio",
            "max_act_time_ratio",
        ):
            value = getattr(self, field_name)
            if value is not None and value < 0:
                raise ValueError(f"{field_name} must be non-negative when set")
        if self.diagnostic_kind == "runtime_ratio":
            required = (
                "gate_name",
                "gate_kind",
                "candidate_latency_ms",
                "baseline_latency_ms",
                "candidate_to_baseline_ratio",
                "max_act_time_ratio",
                "timing_source",
                "device",
                "runtime_sync_policy",
                "runtime_category",
                "gpu_synchronization_evidence",
                "candidate_source_path",
            )
            missing = [field_name for field_name in required if getattr(self, field_name) is None]
            if missing:
                raise ValueError("runtime-ratio repair context missing: " + ", ".join(missing))
            if not self.synchronization_evidence:
                raise ValueError("runtime-ratio repair context requires synchronization_evidence")
        if self.candidate_source_path is not None:
            _non_empty_text(self.candidate_source_path)
        return self


class Ts1NeuralRepresentationGuidance(BaseModel):
    """One candidate-visible TS1 neural representation implementation contract."""

    model_config = ConfigDict(extra="forbid")

    representation: Literal["centralized_mlp", "decentralized_mlp", "gnn_policy"]
    module_pattern: str
    observation_scope: str
    required_metadata: list[str] = Field(default_factory=list)
    implementation_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def guidance_fields_are_explicit(self) -> Ts1NeuralRepresentationGuidance:
        for value in (self.representation, self.module_pattern, self.observation_scope):
            _non_empty_text(value)
        _non_empty_string_list(self.required_metadata, "required_metadata")
        _non_empty_string_list(self.implementation_notes, "implementation_notes")
        return self


class Ts1NeuralImplementationContract(BaseModel):
    """Structured OpenCode-visible TS1 neural implementation contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    contract_name: Literal["ts1_neural_implementation"] = TS1_NEURAL_IMPLEMENTATION_CONTRACT_NAME
    source: Literal["repo_constants_validated_config"] = TS1_NEURAL_IMPLEMENTATION_CONTRACT_SOURCE
    policy_search_representations: list[
        Literal["centralized_mlp", "decentralized_mlp", "gnn_policy"]
    ]
    candidate_policy_class: Literal["CandidatePolicy"] = "CandidatePolicy"
    metadata_preservation_fields: list[str]
    observation_contract: str
    observation_value_use_required: Literal[True] = True
    action_width_source: Literal["context.action_dim"] = "context.action_dim"
    output_shape: Literal["(B, |F|)"] = "(B, |F|)"
    output_semantics: str
    action_format: Literal["raw_representation"] = "raw_representation"
    evaluator_owned_action_decoding: Literal[True] = True
    module_backed_required: Literal[True] = True
    vectorized_device_native_act_required: Literal[True] = True
    setup_outside_act_required: Literal[True] = True
    rollout_act_forbidden: list[str]
    representation_guidance: dict[str, str]
    open_code_visibility: dict[str, Any]

    @model_validator(mode="after")
    def contract_fields_are_closed(self) -> Ts1NeuralImplementationContract:
        required_representations = set(TS1_NEURAL_POLICY_REPRESENTATIONS)
        if set(self.policy_search_representations) != required_representations:
            raise ValueError(
                "policy_search_representations must exactly cover TS1 neural representations"
            )
        if set(self.representation_guidance) != required_representations:
            raise ValueError("representation_guidance must cover every TS1 neural representation")
        for name, guidance in self.representation_guidance.items():
            _non_empty_text(name)
            _non_empty_text(guidance)
        for value in (
            self.observation_contract,
            self.output_semantics,
        ):
            _non_empty_text(value)
        _non_empty_string_list(
            self.metadata_preservation_fields,
            "metadata_preservation_fields",
        )
        _non_empty_string_list(self.rollout_act_forbidden, "rollout_act_forbidden")
        required_metadata = {
            "candidate_metadata_template",
            "expected_outputs.required_metadata_fields",
        }
        missing_metadata = required_metadata - set(self.metadata_preservation_fields)
        if missing_metadata:
            raise ValueError(
                "metadata_preservation_fields missing: " + ", ".join(sorted(missing_metadata))
            )
        required_forbidden = {
            "host_sync",
            "tensor_to_python",
            "per_environment_loops",
            "external_side_effects",
        }
        missing_forbidden = required_forbidden - set(self.rollout_act_forbidden)
        if missing_forbidden:
            raise ValueError(
                "rollout_act_forbidden missing: " + ", ".join(sorted(missing_forbidden))
            )
        if self.open_code_visibility.get("direct_skill_file_read_allowed") is not False:
            raise ValueError("OpenCode visibility must deny direct skill-file reads")
        if self.open_code_visibility.get("workspace_artifact_required") is not False:
            raise ValueError("workspace guide/scaffold artifacts must not be required here")
        return self


_LEGACY_IMPLEMENTATION_PROVENANCE_ALIASES = {
    "opencode_job_manifest_path": "candidate_harness_manifest_path",
    "opencode_run_record_path": "candidate_harness_run_record_path",
    "output_summary_path": "candidate_workspace_output_summary_path",
}


class CandidateImplementationProvenance(BaseModel):
    """Repo-owned provenance for agent-implemented candidate artifacts."""

    model_config = ConfigDict(extra="forbid")

    task_packet_hash: str
    prompt_hash: str
    source_diff_hash: str
    output_summary_hash: str
    review_status: ReviewRecordStatus
    accepted_rejected_reason: str
    candidate_harness_manifest_path: str | None = None
    candidate_harness_run_record_path: str | None = None
    candidate_workspace_output_summary_path: str | None = None
    review_record_path: str | None = None

    @model_validator(mode="before")
    @classmethod
    def map_legacy_opencode_provenance_aliases(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        payload = dict(value)
        for legacy_field, current_field in _LEGACY_IMPLEMENTATION_PROVENANCE_ALIASES.items():
            if legacy_field not in payload:
                continue
            payload.setdefault(current_field, payload[legacy_field])
            payload.pop(legacy_field)
        return payload

    @model_validator(mode="after")
    def required_fields_are_not_empty(self) -> CandidateImplementationProvenance:
        for value in (
            self.task_packet_hash,
            self.prompt_hash,
            self.source_diff_hash,
            self.output_summary_hash,
            self.accepted_rejected_reason,
        ):
            _non_empty_text(value)
        for field_name in (
            "candidate_harness_manifest_path",
            "candidate_harness_run_record_path",
            "candidate_workspace_output_summary_path",
            "review_record_path",
        ):
            value = getattr(self, field_name)
            if value is not None:
                _relative_artifact_path(value, field_name)
        return self

    @property
    def opencode_job_manifest_path(self) -> str | None:
        """Historical alias for legacy OpenCode provenance readers."""
        return self.candidate_harness_manifest_path

    @property
    def opencode_run_record_path(self) -> str | None:
        """Historical alias for legacy OpenCode provenance readers."""
        return self.candidate_harness_run_record_path

    @property
    def output_summary_path(self) -> str | None:
        """Historical alias for legacy OpenCode provenance readers."""
        return self.candidate_workspace_output_summary_path


class MDPElementDeclaration(BaseModel):
    """One MDP element declaration from candidate metadata."""

    model_config = ConfigDict(extra="allow")

    reads: Any = Field(default_factory=list)
    changes: list[str] = Field(default_factory=list)


class ObjectiveDeclaration(BaseModel):
    """Objective declaration, including training-only proxy metadata."""

    model_config = ConfigDict(extra="allow")

    training_proxy: Any | None = None
    final_metric: str = "mean_total_cost"
    changes: list[str] = Field(default_factory=list)


class MDPDeclaration(BaseModel):
    """Candidate MDP declaration.

    Non-empty ``changes`` entries are modeling proposals, not evaluator
    candidates, and are rejected by discovery metadata validation.
    """

    model_config = ConfigDict(extra="forbid")

    state_variables: MDPElementDeclaration = Field(default_factory=MDPElementDeclaration)
    decision_variables: MDPElementDeclaration = Field(default_factory=MDPElementDeclaration)
    exogenous_information: MDPElementDeclaration = Field(default_factory=MDPElementDeclaration)
    transition_function: MDPElementDeclaration = Field(default_factory=MDPElementDeclaration)
    objective_function: ObjectiveDeclaration = Field(default_factory=ObjectiveDeclaration)

    def changed_elements(self) -> list[str]:
        changed: list[str] = []
        for name in (
            "state_variables",
            "decision_variables",
            "exogenous_information",
            "transition_function",
        ):
            element = getattr(self, name)
            if element.changes:
                changed.append(name)
        if self.objective_function.changes:
            changed.append("objective_function")
        return changed


class CandidateMetadata(BaseModel):
    """Normalized discovery candidate metadata."""

    model_config = ConfigDict(extra="allow")

    family: str
    representation: str
    policy_search_representation: str
    hypothesis: str
    mdp_declaration: MDPDeclaration = Field(default_factory=MDPDeclaration)
    allowed_imports: list[str] = Field(default_factory=list)
    mutation_scope: list[str] = Field(default_factory=list)
    device: str
    budgets: CandidateBudgets
    preflight_budget: CandidateGateBudget | None = None
    execution_budget: CandidateGateBudget | None = None
    action_format: Literal["simulator_action", "raw_representation"] = "simulator_action"
    implementation_mechanism: str = "manual_candidate"
    training_config: dict[str, Any] | None = None
    training_config_path: str | None = None
    training_experiment_path: str | None = None
    training_evidence_tier: str | None = None
    model_class: str | None = None
    checkpoint_path: str | None = None
    checkpoint_selection_metric: str | None = None
    implementation_provenance: CandidateImplementationProvenance | None = None

    @model_validator(mode="after")
    def mdp_changes_are_modeling_proposals(self) -> CandidateMetadata:
        changed = self.mdp_declaration.changed_elements()
        if changed:
            raise ValueError(f"candidate metadata declares MDP changes: {changed}")
        return self


class CandidateRecord(BaseModel):
    """Minimum retained candidate record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    candidate_id: str
    family: str
    representation: str
    policy_search_representation: str = "direct_policy"
    action_format: Literal["simulator_action", "raw_representation"] = "simulator_action"
    implementation_mechanism: str = "manual_candidate"
    hypothesis: str
    lineage: CandidateLineage = Field(default_factory=CandidateLineage)
    hashes: CandidateHashes
    mdp_declaration: dict[str, Any]
    allowed_imports: list[str]
    mutation_scope: list[str]
    budgets: CandidateBudgets
    expected_device: str | None = None
    model_class: str | None = None
    training_config_snapshot: str | None = None
    training_config_hash: str | None = None
    training_evidence_tier: str | None = None
    training_ranking_eligible: bool | None = None
    training_budget: dict[str, Any] | None = None
    selected_checkpoint_metric: dict[str, Any] | None = None
    checkpoint_path: str | None = None
    checkpoint_hash: str | None = None
    training_launcher: str | None = None
    distributed_training: bool | None = None
    num_training_ranks: int | None = None
    training_metrics_path: str | None = None
    evaluation_score_path: str | None = None
    implementation_provenance: CandidateImplementationProvenance | None = None
    idea_ids: list[str] = Field(default_factory=list)
    selector_decision_id: str | None = None
    combination_plan_id: str | None = None
    ablation_arm_id: str | None = None
    prompt_summary: str
    artifact_paths: dict[str, str] = Field(default_factory=dict)


class TS2PassThroughArtifactRef(BaseModel):
    """Run-relative artifact reference used by the TS2 pass-through resolver."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    path: str
    hash: str | None = None
    node_ids: list[str] = Field(default_factory=list)
    record_ids: list[str] = Field(default_factory=list)


class ContractDiagnostic(BaseModel):
    """Redacted diagnostic shared by contract-sensitive discovery artifacts."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: ContractDiagnosticSeverity
    classification_impact: ContractDiagnosticClassificationImpact
    missing_or_invalid_field: str | None = None
    producer: str
    consumer: str
    owner: str
    owning_contract: str
    path_or_command: str
    redacted_remediation_hint: str

    @field_validator(
        "code",
        "severity",
        "classification_impact",
        "missing_or_invalid_field",
        "producer",
        "consumer",
        "owner",
        "owning_contract",
        "path_or_command",
        "redacted_remediation_hint",
        mode="before",
    )
    @classmethod
    def diagnostic_text_is_redacted(cls, value: str | None) -> str | None:
        return _redact_diagnostic_value(value)

    @model_validator(mode="after")
    def diagnostic_fields_are_explicit(self) -> ContractDiagnostic:
        for value in (
            self.code,
            self.severity,
            self.classification_impact,
            self.producer,
            self.consumer,
            self.owner,
            self.owning_contract,
            self.path_or_command,
            self.redacted_remediation_hint,
        ):
            _non_empty_text(value)
        return self


def contract_diagnostic(
    *,
    code: str,
    severity: ContractDiagnosticSeverity,
    classification_impact: ContractDiagnosticClassificationImpact,
    missing_or_invalid_field: str | None,
    producer: str,
    consumer: str,
    owner: str,
    owning_contract: str,
    path_or_command: str,
    redacted_remediation_hint: str,
    hidden_seed_ids: list[int] | None = None,
) -> ContractDiagnostic:
    """Build a redacted diagnostic with the shared discovery contract fields."""
    return ContractDiagnostic(
        code=_redact_diagnostic_text(code, hidden_seed_ids),
        severity=severity,
        classification_impact=classification_impact,
        missing_or_invalid_field=(
            _redact_diagnostic_text(missing_or_invalid_field, hidden_seed_ids)
            if missing_or_invalid_field is not None
            else None
        ),
        producer=_redact_diagnostic_text(producer, hidden_seed_ids),
        consumer=_redact_diagnostic_text(consumer, hidden_seed_ids),
        owner=_redact_diagnostic_text(owner, hidden_seed_ids),
        owning_contract=_redact_diagnostic_text(owning_contract, hidden_seed_ids),
        path_or_command=_redact_diagnostic_text(path_or_command, hidden_seed_ids),
        redacted_remediation_hint=_redact_diagnostic_text(
            redacted_remediation_hint,
            hidden_seed_ids,
        ),
    )


def redact_contract_diagnostic(
    diagnostic: ContractDiagnostic,
    *,
    hidden_seed_ids: list[int] | None = None,
) -> ContractDiagnostic:
    """Return a copy with hidden seed ids and obvious credential values removed."""
    return contract_diagnostic(
        code=diagnostic.code,
        severity=diagnostic.severity,
        classification_impact=diagnostic.classification_impact,
        missing_or_invalid_field=diagnostic.missing_or_invalid_field,
        producer=diagnostic.producer,
        consumer=diagnostic.consumer,
        owner=diagnostic.owner,
        owning_contract=diagnostic.owning_contract,
        path_or_command=diagnostic.path_or_command,
        redacted_remediation_hint=diagnostic.redacted_remediation_hint,
        hidden_seed_ids=hidden_seed_ids,
    )


class TS2PassThroughResolvedCandidate(BaseModel):
    """Resolver outcome for one candidate-store NN candidate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    candidate_id: str | None = None
    resolver_status: TS2PassThroughResolverStatus
    exclusion_reason: TS2PassThroughExclusionReason | None = None
    exclusion_message: str | None = None
    candidate_ref: str | None = None
    candidate_ref_for_cli: str | None = None
    source_kind: str
    family: str
    representation: str
    policy_search_representation: str
    action_format: str
    implementation_mechanism: str
    runner_status: str
    ts1_score_status: str | None = None
    ts1_seed_split: str | None = None
    ts1_scenario: str | None = None
    primary_metric: float | None = None
    baseline_comparison_ids: list[str] = Field(default_factory=list)
    score_path: str | None = None
    candidate_record_path: str | None = None
    artifact_refs: list[TS2PassThroughArtifactRef] = Field(default_factory=list)
    diagnostics: list[ContractDiagnostic] = Field(default_factory=list)

    @model_validator(mode="after")
    def exclusion_fields_match_status(self) -> TS2PassThroughResolvedCandidate:
        if self.resolver_status == "selected" and self.exclusion_reason is not None:
            raise ValueError("selected TS2 candidates must not include an exclusion reason")
        if self.resolver_status == "excluded" and self.exclusion_reason is None:
            raise ValueError("excluded TS2 candidates must include an exclusion reason")
        return self


class TS2PassThroughResolution(BaseModel):
    """Artifact-backed resolver output for TS1-passing NN candidates."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_dir: str
    candidate_store_path: str
    selected_count: int
    excluded_count: int
    candidates: list[TS2PassThroughResolvedCandidate] = Field(default_factory=list)


class TS2PassThroughCandidateResult(BaseModel):
    """Per-candidate TS2 pass-through status persisted by the batch workflow."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    candidate_id: str | None = None
    status: TS2PassThroughStatus
    gate_name: str
    gate_kind: str
    gate_target: dict[str, Any]
    gate_action_shape: str | None = None
    candidate_ref: str | None = None
    ts1_score_path: str | None = None
    ts1_candidate_record_path: str | None = None
    ts2_score_path: str | None = None
    ts2_candidate_record_path: str | None = None
    ts2_run_dir: str | None = None
    ts2_gate_artifact_path: str | None = None
    primary_metric: float | None = None
    runtime_sec: float | None = None
    peak_memory_bytes: int | None = None
    exclusion_reason: TS2PassThroughExclusionReason | None = None
    exclusion_message: str | None = None
    artifact_refs: list[TS2PassThroughArtifactRef] = Field(default_factory=list)
    diagnostics: list[ContractDiagnostic] = Field(default_factory=list)

    @model_validator(mode="after")
    def result_fields_match_status(self) -> TS2PassThroughCandidateResult:
        if self.status == "excluded" and self.exclusion_reason is None:
            raise ValueError("excluded TS2 pass-through results require an exclusion reason")
        if self.status in {"passed", "failed"} and self.ts2_score_path is None:
            raise ValueError("evaluated TS2 pass-through results require a score path")
        return self


class TS2PassThroughManifest(BaseModel):
    """Aggregate TS2 pass-through artifact for a discovery run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    artifact_type: Literal["ts2_pass_through_manifest"] = "ts2_pass_through_manifest"
    created_at: str
    discovery_config_path: str
    run_dir: str
    output_dir: str
    gate_name: str
    gate_kind: str
    gate_target: dict[str, Any]
    gate_action_shape: str | None = None
    candidate_store_path: str
    resolver: TS2PassThroughResolution
    candidate_results: list[TS2PassThroughCandidateResult] = Field(default_factory=list)
    counts: dict[str, int]
    redaction_audit: dict[str, Any]
    artifact_paths: dict[str, Any]


class FinalReportArtifactRef(BaseModel):
    """Hash-addressed artifact citation for the final findings report."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    path: str
    hash: str | None = None
    hash_basis: ContextHashBasis | None = "persisted_bytes"
    candidate_visible: bool = False

    @model_validator(mode="after")
    def citation_fields_are_valid(self) -> FinalReportArtifactRef:
        _non_empty_text(self.kind)
        _relative_artifact_path(self.path, "final_report_artifact_ref.path")
        if self.hash is not None:
            _non_empty_text(self.hash)
            if len(self.hash) != 64 or any(char not in "0123456789abcdef" for char in self.hash):
                raise ValueError("final report artifact ref hash must be a sha256 hex digest")
            if self.hash_basis is None:
                raise ValueError("hash_basis is required when hash is present")
        return self


class FinalReportBaselineComparison(BaseModel):
    """Reported comparison against configured `(s,S)` or trivial policy baselines."""

    model_config = ConfigDict(extra="forbid")

    baseline_id: str
    comparison_kind: Literal["configured_ss", "trivial_policy", "other"]
    delta_mean_total_cost: float
    percent_delta_mean_total_cost: float
    common_random_numbers: bool
    better_than_baseline: bool
    reason: str | None = None
    source_artifact_paths: list[str] = Field(default_factory=list)
    source_hashes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def comparison_cites_source(self) -> FinalReportBaselineComparison:
        _non_empty_text(self.baseline_id)
        if not self.source_artifact_paths:
            raise ValueError("final report baseline comparisons require artifact paths")
        for path in self.source_artifact_paths:
            _relative_artifact_path(path, "baseline_comparison.source_artifact_paths")
        return self


class FinalReportCandidateFinding(BaseModel):
    """One candidate's artifact-backed final-study finding."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    candidate_id: str | None = None
    source_kind: str
    family: str
    representation: str
    policy_search_representation: str
    action_format: str
    implementation_mechanism: str
    lineage: dict[str, Any] = Field(default_factory=dict)
    training_status: dict[str, Any] = Field(default_factory=dict)
    ts1_status: dict[str, Any] = Field(default_factory=dict)
    ts2_status: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    baseline_comparisons: list[FinalReportBaselineComparison] = Field(default_factory=list)
    beat_configured_ss: bool = False
    beat_trivial_policy: bool = False
    kpi_movement: dict[str, Any] = Field(default_factory=dict)
    runtime_memory: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    failure_categories: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    diagnostics: list[ContractDiagnostic] = Field(default_factory=list)
    artifact_refs: list[FinalReportArtifactRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def finding_has_citations(self) -> FinalReportCandidateFinding:
        for value in (
            self.node_id,
            self.source_kind,
            self.family,
            self.representation,
            self.policy_search_representation,
            self.action_format,
            self.implementation_mechanism,
        ):
            _non_empty_text(value)
        if not self.artifact_refs:
            raise ValueError("final report candidate findings require artifact citations")
        return self


class FinalReportPromotionPackageStatus(BaseModel):
    """Report-level status of optional promotion package evidence."""

    model_config = ConfigDict(extra="forbid")

    status: PromotionPackageReportStatus
    reason: str
    candidate_node_id: str | None = None
    artifact_refs: list[FinalReportArtifactRef] = Field(default_factory=list)
    blocker_categories: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def promotion_status_reason_is_present(self) -> FinalReportPromotionPackageStatus:
        _non_empty_text(self.reason)
        if self.status in {"ready", "blocked"} and not self.artifact_refs:
            raise ValueError("attempted promotion package statuses require artifact citations")
        return self


class FinalReportRedactionAudit(BaseModel):
    """Redaction result for report output and source artifacts."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["passed", "failed"]
    hidden_seed_ids_absent: bool
    credentials_absent: bool
    hidden_stress_paths_absent: bool
    scanned_artifact_paths: list[str] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def redaction_status_matches_flags(self) -> FinalReportRedactionAudit:
        for path in self.scanned_artifact_paths:
            _relative_artifact_path(path, "redaction_audit.scanned_artifact_paths")
        expected = (
            self.hidden_seed_ids_absent
            and self.credentials_absent
            and self.hidden_stress_paths_absent
        )
        if (self.status == "passed") != expected:
            raise ValueError("redaction audit status must match redaction flags")
        return self


class FinalFindingsReport(BaseModel):
    """Durable artifact-backed closeout report for the 10-NN discovery study."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    artifact_type: Literal["final_findings_report"] = "final_findings_report"
    report_id: str
    report_hash: str
    created_at: str
    run_dir: str
    discovery_config_path: str
    classification: FinalReportClassification
    summary: dict[str, Any]
    study_contract: dict[str, Any]
    candidates: list[FinalReportCandidateFinding] = Field(default_factory=list)
    promotion_package: FinalReportPromotionPackageStatus
    redaction_audit: FinalReportRedactionAudit
    blockers: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: list[ContractDiagnostic] = Field(default_factory=list)
    source_artifact_refs: list[FinalReportArtifactRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def report_is_hash_addressed_and_cited(self) -> FinalFindingsReport:
        for value in (
            self.report_id,
            self.report_hash,
            self.created_at,
            self.run_dir,
            self.discovery_config_path,
        ):
            _non_empty_text(value)
        if len(self.report_hash) != 64 or any(
            char not in "0123456789abcdef" for char in self.report_hash
        ):
            raise ValueError("report_hash must be a sha256 hex digest")
        if not self.source_artifact_refs:
            raise ValueError("final findings reports require source artifact citations")
        return self


class ContractCheckDiagnostic(ContractDiagnostic):
    """One offline discovery contract-check diagnostic."""

    model_config = ConfigDict(extra="forbid")


class ContractCheckSummary(BaseModel):
    """Aggregated diagnostic counts for the contract-check report."""

    model_config = ConfigDict(extra="forbid")

    diagnostic_count: int
    error_count: int
    warning_count: int
    info_count: int
    highest_severity: Literal["none", "info", "warning", "error", "fatal"]

    @model_validator(mode="after")
    def summary_counts_are_consistent(self) -> ContractCheckSummary:
        for field_name in ("diagnostic_count", "error_count", "warning_count", "info_count"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.error_count + self.warning_count + self.info_count > self.diagnostic_count:
            raise ValueError("summary diagnostic counts exceed diagnostic_count")
        return self


class ContractCheckRedaction(BaseModel):
    """Redaction flags for contract-check output."""

    model_config = ConfigDict(extra="forbid")

    hidden_seed_ids_absent: bool
    hidden_stress_details_absent: bool
    credentials_absent: bool


class ContractCheckReport(BaseModel):
    """Machine-readable discovery contract preflight report."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    command: Literal["discover-contract-check"] = "discover-contract-check"
    status: ContractCheckStatus
    discovery_config_path: str
    run_dir: str | None = None
    offline: Literal[True] = True
    summary: ContractCheckSummary
    diagnostics: list[ContractCheckDiagnostic] = Field(default_factory=list)
    redaction: ContractCheckRedaction

    @field_validator("discovery_config_path", "run_dir", mode="before")
    @classmethod
    def report_paths_are_redacted(cls, value: str | None) -> str | None:
        return _redact_diagnostic_value(value)

    @model_validator(mode="after")
    def report_status_matches_diagnostics(self) -> ContractCheckReport:
        _non_empty_text(self.discovery_config_path)
        if self.run_dir is not None:
            _non_empty_text(self.run_dir)
        has_hard_diagnostic = any(
            diagnostic.severity in {"error", "fatal"} for diagnostic in self.diagnostics
        )
        if self.status == "passed" and has_hard_diagnostic:
            raise ValueError("passed contract-check reports cannot include error diagnostics")
        if self.status == "failed" and not has_hard_diagnostic:
            raise ValueError("failed contract-check reports require error diagnostics")
        return self


class PreHandoffValidationReport(BaseModel):
    """Narrow generated-candidate validation report before review/evaluation handoff."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    validation_name: Literal["producer_pre_handoff_static_validation"] = (
        "producer_pre_handoff_static_validation"
    )
    status: Literal["passed", "failed"]
    candidate_source_path: str
    owning_contract: str
    gate_name: str
    gate_kind: str
    report_artifact_id: str = "implementation/pre_handoff_validation.json"
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    static_scan: dict[str, Any]
    repair_context: FailureRepairContext | None = None
    runtime_gates_launched: Literal[False] = False
    ranking_gates_launched: Literal[False] = False
    ts2_or_promotion_gates_launched: Literal[False] = False

    @field_validator(
        "candidate_source_path",
        "owning_contract",
        "gate_name",
        "gate_kind",
        "report_artifact_id",
        "failure_reason",
        mode="before",
    )
    @classmethod
    def pre_handoff_text_is_redacted(cls, value: str | None) -> str | None:
        return _redact_diagnostic_value(value)

    @model_validator(mode="after")
    def pre_handoff_fields_match_status(self) -> PreHandoffValidationReport:
        for value in (
            self.candidate_source_path,
            self.owning_contract,
            self.gate_name,
            self.gate_kind,
            self.report_artifact_id,
        ):
            _non_empty_text(value)
        if self.status == "failed" and self.failure_category is None:
            raise ValueError("failed pre-handoff validation requires failure_category")
        if self.status == "passed" and self.failure_category is not None:
            raise ValueError("passed pre-handoff validation must not include failure_category")
        if not self.static_scan:
            raise ValueError("static_scan must not be empty")
        return self


class BaselineEvidencePack(BaseModel):
    """Reproducible baseline evidence bundle for later discovery phases."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    baseline_pack_id: str
    created_at: str
    objective: dict[str, Any]
    constraints: dict[str, Any]
    purpose: str = ""
    gate_name: str = ""
    ranking_eligible: bool = False
    candidate_context_role: str = ""
    scenario: str
    scenario_config_snapshot_path: str
    baseline_policy_ref: str
    baseline_policy_kind: str
    allowed_mutation_surface: list[str]
    evaluation_budget: dict[str, Any]
    seed_split_summaries: dict[str, Any]
    metrics: dict[str, float]
    component_kpis: dict[str, Any]
    baseline_comparisons: list[BaselineComparison] = Field(default_factory=list)
    gate_results: list[GateResult] = Field(default_factory=list)
    hardware: dict[str, Any] = Field(default_factory=dict)
    commands: list[dict[str, Any]]
    artifact_paths: dict[str, str]
    baseline_policy_hash: str
    resolved_config_hash: str
    score_hash: str
    pack_hash: str
    trivial_baseline_comparisons: list[BaselineComparison] = Field(default_factory=list)
    ts1_readiness_checklist: dict[str, Any] | None = None
    known_limitations: list[str] = Field(default_factory=list)
    human_notes: str | None = None
    dashboard_links: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def required_text_is_not_empty(self) -> BaselineEvidencePack:
        budget_gate_name = _baseline_gate_name(self.evaluation_budget)
        if self.gate_name.strip():
            if budget_gate_name and self.gate_name != budget_gate_name:
                raise ValueError(
                    "gate_name must match evaluation_budget.gate when both are present"
                )
        else:
            self.gate_name = budget_gate_name
        gate_kind = _baseline_gate_kind(self.evaluation_budget, self.gate_name)
        expected_ranking_eligible = _baseline_ranking_eligible(gate_kind)
        if "ranking_eligible" not in self.__pydantic_fields_set__:
            self.ranking_eligible = expected_ranking_eligible
        if gate_kind in _BASELINE_NON_RANKING_GATE_KINDS and self.ranking_eligible:
            raise ValueError(
                f"{gate_kind} baseline evidence is non-ranking and cannot be ranking_eligible"
            )
        if gate_kind == "ts1_search_ranking" and not self.ranking_eligible:
            raise ValueError("TS1 search baseline evidence must be ranking_eligible")
        if not self.purpose.strip():
            self.purpose = _baseline_purpose(gate_kind, self.scenario)
        if not self.candidate_context_role.strip():
            self.candidate_context_role = _baseline_context_role(gate_kind)
        if (
            gate_kind == "baseline_smoke"
            and self.candidate_context_role != "non_ranking_smoke_wiring_evidence"
        ):
            raise ValueError(
                "baseline_smoke evidence must use candidate_context_role "
                "'non_ranking_smoke_wiring_evidence'"
            )
        if self.ranking_eligible and self.candidate_context_role.startswith("non_ranking"):
            raise ValueError("ranking-eligible baseline evidence cannot use a non-ranking role")
        for value in (
            self.baseline_pack_id,
            self.created_at,
            self.purpose,
            self.gate_name,
            self.candidate_context_role,
            self.scenario,
            self.scenario_config_snapshot_path,
            self.baseline_policy_ref,
            self.baseline_policy_kind,
            self.baseline_policy_hash,
            self.resolved_config_hash,
            self.score_hash,
            self.pack_hash,
        ):
            _non_empty_text(value)
        return self


class DiscoverySourceArtifactRef(BaseModel):
    """Hash-addressed source artifact consumed by a bounded context artifact."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    path: str
    kind: str
    hash: str
    candidate_visible: bool
    hash_basis: ContextHashBasis

    @model_validator(mode="after")
    def required_fields_are_valid(self) -> DiscoverySourceArtifactRef:
        for value in (self.artifact_id, self.path, self.kind, self.hash):
            _non_empty_text(value)
        _relative_artifact_path(self.path, "source_artifact_refs.path")
        return self


class DiscoveryContextBudgetReport(BaseModel):
    """Emitted budget accounting for one bounded context section."""

    model_config = ConfigDict(extra="forbid")

    max_items: int
    max_chars_per_item: int
    max_total_chars: int
    max_bytes: int | None = None
    raw_source_count: int
    included_count: int
    omitted_count: int
    emitted_chars: int
    emitted_bytes: int
    truncation_reason: str | None = None
    inclusion_reason: str

    @model_validator(mode="after")
    def budget_report_values_are_valid(self) -> DiscoveryContextBudgetReport:
        for field_name in ("max_items", "max_chars_per_item", "max_total_chars"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if self.max_bytes is not None and self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive when set")
        for field_name in (
            "raw_source_count",
            "included_count",
            "omitted_count",
            "emitted_chars",
            "emitted_bytes",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.included_count + self.omitted_count > self.raw_source_count:
            raise ValueError("included_count + omitted_count cannot exceed raw_source_count")
        _non_empty_text(self.inclusion_reason)
        if self.truncation_reason is not None:
            _non_empty_text(self.truncation_reason)
        return self


class DiscoveryRedactionAudit(BaseModel):
    """Seed and hidden-stress leak audit for prompt-facing context artifacts."""

    model_config = ConfigDict(extra="forbid")

    hidden_seed_ids_absent: Literal[True] = True
    hidden_stress_paths_absent: Literal[True] = True
    promotion_per_seed_traces_absent: Literal[True] = True
    scanned_artifact_paths: list[str]

    @model_validator(mode="after")
    def scanned_paths_are_valid(self) -> DiscoveryRedactionAudit:
        _non_empty_string_list(self.scanned_artifact_paths, "scanned_artifact_paths")
        for path in self.scanned_artifact_paths:
            _relative_artifact_path(path, "scanned_artifact_paths")
        return self


class DiscoveryConsumerContract(BaseModel):
    """Allowed consumers and citation requirements for context artifacts."""

    model_config = ConfigDict(extra="forbid")

    allowed_consumers: list[DiscoveryContextConsumer]
    fail_closed_requirements: list[str]
    required_downstream_citation_fields: list[str]

    @model_validator(mode="after")
    def consumer_contract_is_explicit(self) -> DiscoveryConsumerContract:
        if not self.allowed_consumers:
            raise ValueError("allowed_consumers must not be empty")
        _non_empty_string_list(self.fail_closed_requirements, "fail_closed_requirements")
        _non_empty_string_list(
            self.required_downstream_citation_fields,
            "required_downstream_citation_fields",
        )
        return self


class DiscoveryEvidenceSection(BaseModel):
    """One typed, bounded evidence summary section."""

    model_config = ConfigDict(extra="forbid")

    section_id: str
    section_type: EvidenceSectionType
    entries: list[dict[str, Any]] = Field(default_factory=list)
    inclusion_reason: str
    omitted_count: int = 0
    source_score_hashes: dict[str, str] = Field(default_factory=dict)
    source_record_hashes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def section_fields_are_valid(self) -> DiscoveryEvidenceSection:
        _non_empty_text(self.section_id)
        _non_empty_text(self.inclusion_reason)
        if self.omitted_count < 0:
            raise ValueError("omitted_count must be non-negative")
        for mapping_name in ("source_score_hashes", "source_record_hashes"):
            mapping = getattr(self, mapping_name)
            for key, value in mapping.items():
                _non_empty_text(key)
                _non_empty_text(value)
        return self


class DiscoveryEvidencePack(BaseModel):
    """Shared seed-redacted evidence summary for planning and analysis context."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    evidence_pack_id: str
    evidence_pack_hash: str
    created_at: str
    hash_basis: ContextHashBasis = "canonical_json"
    source_artifact_refs: list[DiscoverySourceArtifactRef]
    sections: list[DiscoveryEvidenceSection]
    budget_report: dict[str, DiscoveryContextBudgetReport]
    redaction_audit: DiscoveryRedactionAudit
    consumer_contract: DiscoveryConsumerContract

    @model_validator(mode="after")
    def evidence_pack_contract_is_complete(self) -> DiscoveryEvidencePack:
        for value in (self.evidence_pack_id, self.evidence_pack_hash, self.created_at):
            _non_empty_text(value)
        if not self.source_artifact_refs:
            raise ValueError("source_artifact_refs must not be empty")
        if not self.sections:
            raise ValueError("sections must not be empty")
        if not self.budget_report:
            raise ValueError("budget_report must not be empty")
        for section_name in self.budget_report:
            _non_empty_text(section_name)
        if "evidence_pack_hash" not in self.consumer_contract.required_downstream_citation_fields:
            raise ValueError("consumer_contract must require evidence_pack_hash citation")
        return self


class DiscoveryIdeaCatalogEntry(BaseModel):
    """Compact idea entry selected from the live index for working context."""

    model_config = ConfigDict(extra="forbid")

    idea_id: str
    lifecycle_status: IdeaStatus
    catalog_visibility: CatalogVisibility
    inclusion_reason: str
    omitted_count: int = 0
    full_record_hash: str
    full_record_path: str
    compact_summary_hash: str

    @model_validator(mode="after")
    def idea_catalog_entry_fields_are_valid(self) -> DiscoveryIdeaCatalogEntry:
        for value in (
            self.idea_id,
            self.inclusion_reason,
            self.full_record_hash,
            self.full_record_path,
            self.compact_summary_hash,
        ):
            _non_empty_text(value)
        _relative_artifact_path(self.full_record_path, "full_record_path")
        if self.omitted_count < 0:
            raise ValueError("omitted_count must be non-negative")
        return self


class DiscoveryCandidateEvidenceRef(BaseModel):
    """Reference from a context pack to a bounded evidence-pack section."""

    model_config = ConfigDict(extra="forbid")

    evidence_pack_id: str
    evidence_pack_hash: str
    section_id: str
    section_type: EvidenceSectionType
    inclusion_reason: str
    omitted_count_summary: dict[str, int] = Field(default_factory=dict)
    source_score_hashes: dict[str, str] = Field(default_factory=dict)
    source_record_hashes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def candidate_evidence_ref_fields_are_valid(self) -> DiscoveryCandidateEvidenceRef:
        for value in (
            self.evidence_pack_id,
            self.evidence_pack_hash,
            self.section_id,
            self.inclusion_reason,
        ):
            _non_empty_text(value)
        for key, count in self.omitted_count_summary.items():
            _non_empty_text(key)
            if count < 0:
                raise ValueError("omitted_count_summary values must be non-negative")
        for mapping_name in ("source_score_hashes", "source_record_hashes"):
            mapping = getattr(self, mapping_name)
            for key, value in mapping.items():
                _non_empty_text(key)
                _non_empty_text(value)
        if not self.source_score_hashes and not self.source_record_hashes:
            raise ValueError(
                "candidate evidence references require source_score_hashes or source_record_hashes"
            )
        return self


class DiscoveryContextPack(BaseModel):
    """Bounded, seed-redacted LLM/NAT working context boundary."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    context_pack_id: str
    context_pack_hash: str
    created_at: str
    hash_basis: ContextHashBasis = "canonical_json"
    source_artifact_refs: list[DiscoverySourceArtifactRef]
    idea_catalog: list[DiscoveryIdeaCatalogEntry] = Field(default_factory=list)
    candidate_evidence: list[DiscoveryCandidateEvidenceRef] = Field(default_factory=list)
    budget_report: dict[str, DiscoveryContextBudgetReport]
    redaction_audit: DiscoveryRedactionAudit
    consumer_contract: DiscoveryConsumerContract

    @model_validator(mode="after")
    def context_pack_contract_is_complete(self) -> DiscoveryContextPack:
        for value in (self.context_pack_id, self.context_pack_hash, self.created_at):
            _non_empty_text(value)
        if not self.source_artifact_refs:
            raise ValueError("source_artifact_refs must not be empty")
        if not self.idea_catalog and not self.candidate_evidence:
            raise ValueError("context pack requires idea_catalog or candidate_evidence")
        if not self.budget_report:
            raise ValueError("budget_report must not be empty")
        for section_name in self.budget_report:
            _non_empty_text(section_name)
        if "context_pack_hash" not in self.consumer_contract.required_downstream_citation_fields:
            raise ValueError("consumer_contract must require context_pack_hash citation")
        return self


class IdeaMdpGrounding(BaseModel):
    """MDP-specific grounding for an idea proposed before implementation."""

    model_config = ConfigDict(extra="forbid")

    state_features: list[str]
    action_mapping: str
    objective_kpi_hypothesis: dict[str, Any]
    evaluation_plan: list[str]

    @model_validator(mode="after")
    def required_fields_are_not_empty(self) -> IdeaMdpGrounding:
        if not self.state_features:
            raise ValueError("state_features must not be empty")
        if not self.evaluation_plan:
            raise ValueError("evaluation_plan must not be empty")
        for value in [*self.state_features, self.action_mapping, *self.evaluation_plan]:
            _non_empty_text(value)
        if not self.objective_kpi_hypothesis:
            raise ValueError("objective_kpi_hypothesis must not be empty")
        return self


class IdeaRecord(BaseModel):
    """One candidate idea retained before implementation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    idea_id: str
    created_at: str
    source: str
    mechanism: str
    expected_kpi_impact: dict[str, Any]
    novelty_diversity_tag: str
    risk: str
    mutation_surface: list[str]
    prior_evidence_artifact_ids: list[str] = Field(default_factory=list)
    evaluation_cost_estimate: dict[str, Any]
    status: IdeaStatus
    idea_hash: str
    parent_idea_ids: list[str] = Field(default_factory=list)
    compatible_idea_ids: list[str] = Field(default_factory=list)
    conflicting_idea_ids: list[str] = Field(default_factory=list)
    ablation_requirements: list[str] = Field(default_factory=list)
    user_preference_tags: list[str] = Field(default_factory=list)
    selector_notes: str | None = None
    mdp_grounding: IdeaMdpGrounding | None = None

    @model_validator(mode="after")
    def required_text_is_not_empty(self) -> IdeaRecord:
        for value in (
            self.idea_id,
            self.created_at,
            self.source,
            self.mechanism,
            self.novelty_diversity_tag,
            self.risk,
            self.idea_hash,
        ):
            _non_empty_text(value)
        if not self.mutation_surface:
            raise ValueError("mutation_surface must not be empty")
        return self


class CodingTaskPacket(BaseModel):
    """Artifact-bound task packet for a coding agent or human implementer."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    task_packet_id: str
    created_at: str
    prompt_id: str
    idea_ids: list[str]
    selector_decision_id: str
    baseline_pack_id: str
    allowed_mutation_surface: list[str]
    candidate_api_contract: dict[str, Any]
    candidate_metadata_template: dict[str, Any]
    expected_outputs: dict[str, Any]
    artifact_output_dir: str
    review_gate_requirements: dict[str, Any]
    evaluation_plan: dict[str, Any]
    governance_constraints: dict[str, Any]
    task_packet_hash: str
    prompt_hash: str
    input_artifact_hashes: dict[str, str]
    context_pack_ref: dict[str, Any] = Field(default_factory=dict)
    context_pack_budget_report: dict[str, DiscoveryContextBudgetReport] = Field(
        default_factory=dict
    )
    contract_refs: dict[str, Any] = Field(default_factory=dict)
    budget_report: dict[str, DiscoveryContextBudgetReport] = Field(default_factory=dict)
    human_approval_id: str | None = None
    coding_agent_profile: CodingAgentProfile = RUNTIME_NEUTRAL_CODING_PROFILE
    repair_context: dict[str, Any] | None = None
    ablation_plan_id: str | None = None
    combination_parent_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def required_text_and_lists_are_valid(self) -> CodingTaskPacket:
        for value in (
            self.task_packet_id,
            self.created_at,
            self.prompt_id,
            self.selector_decision_id,
            self.baseline_pack_id,
            self.artifact_output_dir,
            self.task_packet_hash,
            self.prompt_hash,
        ):
            _non_empty_text(value)
        if not self.idea_ids:
            raise ValueError("idea_ids must not be empty")
        if not self.allowed_mutation_surface:
            raise ValueError("allowed_mutation_surface must not be empty")
        _non_empty_string_map(self.input_artifact_hashes, "input_artifact_hashes")
        if self.context_pack_ref:
            context_artifact_id = self.context_pack_ref.get("context_pack_artifact_id")
            if not isinstance(context_artifact_id, str) or not context_artifact_id.strip():
                raise ValueError("context_pack_ref.context_pack_artifact_id must not be empty")
            context_hash = self.context_pack_ref.get("context_pack_hash")
            if not isinstance(context_hash, str) or not context_hash.strip():
                raise ValueError("context_pack_ref.context_pack_hash must not be empty")
            recorded_context_hash = self.input_artifact_hashes.get(context_artifact_id.strip())
            if recorded_context_hash != context_hash.strip():
                raise ValueError(
                    "input_artifact_hashes must cite context_pack_hash at "
                    f"{context_artifact_id.strip()!r}"
                )
        if self.coding_agent_profile not in SUPPORTED_CODING_AGENT_PROFILES:
            raise ValueError(
                "coding_agent_profile must use a runtime-neutral coding profile or "
                "the historical OpenCode alias"
            )
        return self


class OpenCodeJobManifest(BaseModel):
    """Strict handoff manifest for one repo-owned OpenCode invocation.

    The manifest is provenance and execution intent only. It cannot define
    simulator transitions, scoring, baselines, or promotion evidence.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    manifest_id: str
    created_at: str
    task_packet_id: str
    prompt_hash: str
    input_artifact_hashes: dict[str, str]
    coding_agent_profile: str
    run_dir: str
    workspace_path: str
    timeout_sec: int
    command_template_hash: str
    redaction_status: NatRedactionStatus
    required_outputs: dict[str, str]
    allowed_output_paths: list[str]
    output_hashes: dict[str, str] = Field(default_factory=dict)
    validation_intent: dict[str, Any]
    opencode_session_output_required: Literal[True] = True
    candidate_harness_runtime: CandidateHarnessRuntime = "opencode_legacy"
    agent_runtime: AgentRuntimeName | None = None
    graph_id: str | None = None
    thread_id: str | None = None
    run_id: str | None = None
    backend_routes_hash: str | None = None
    permission_profile_hash: str | None = None
    virtual_workspace: bool = False
    filesystem_tool_access: str | None = None

    @model_validator(mode="after")
    def manifest_fields_are_valid(self) -> OpenCodeJobManifest:
        for value in (
            self.manifest_id,
            self.created_at,
            self.task_packet_id,
            self.prompt_hash,
            self.coding_agent_profile,
            self.run_dir,
            self.workspace_path,
            self.command_template_hash,
        ):
            _non_empty_text(value)
        _non_empty_string_map(self.input_artifact_hashes, "input_artifact_hashes")
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        if self.redaction_status == "failed":
            raise ValueError("OpenCode job manifests cannot have redaction_status='failed'")
        if not self.output_hashes and self.redaction_status != "not_scanned":
            raise ValueError(
                "pre-run OpenCode job manifests require redaction_status='not_scanned'"
            )
        if self.output_hashes and self.redaction_status != "passed":
            raise ValueError("finalized OpenCode job manifests require redaction_status='passed'")
        self.coding_agent_profile = _candidate_harness_profile(
            self.coding_agent_profile,
            runtime=self.candidate_harness_runtime,
            record_name="candidate harness job manifests",
        )
        _validate_candidate_harness_runtime_fields(self)
        if not self.validation_intent:
            raise ValueError("validation_intent must not be empty")

        missing = sorted(
            set(CANDIDATE_WORKSPACE_REQUIRED_OUTPUT_KEYS) - set(self.required_outputs)
        )
        if missing:
            raise ValueError(f"required_outputs missing keys: {missing}")
        allowed = set(self.allowed_output_paths)
        _non_empty_string_list(self.allowed_output_paths, "allowed_output_paths")
        for path in self.allowed_output_paths:
            _relative_artifact_path(path, "allowed_output_paths")
        for key, path in self.required_outputs.items():
            _non_empty_text(key)
            _relative_artifact_path(path, f"required_outputs.{key}")
            if path not in allowed:
                raise ValueError(f"required output path is not allowlisted: {path}")
        for key, value in self.output_hashes.items():
            _relative_artifact_path(key, "output_hashes")
            _non_empty_text(value)
        return self


class CandidateWorkspaceOutputSummary(BaseModel):
    """Accepted outputs from a controlled candidate workspace."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    output_summary_id: str
    task_packet_id: str
    prompt_hash: str
    input_artifact_hashes: dict[str, str]
    coding_agent_profile: str
    run_dir: str
    workspace_path: str
    timeout_sec: int
    command_template_hash: str
    redaction_status: NatRedactionStatus
    candidate_module_path: str
    candidate_metadata_path: str
    run_log_path: str
    file_hash_manifest_path: str
    opencode_session_output_reference: str
    opencode_session_output_hash: str
    validation_intent: dict[str, Any]
    accepted_output_paths: list[str]
    output_hashes: dict[str, str]
    candidate_harness_runtime: CandidateHarnessRuntime = "opencode_legacy"
    agent_runtime: AgentRuntimeName | None = None
    graph_id: str | None = None
    thread_id: str | None = None
    run_id: str | None = None
    backend_routes_hash: str | None = None
    permission_profile_hash: str | None = None
    virtual_workspace: bool = False
    filesystem_tool_access: str | None = None

    @model_validator(mode="after")
    def output_summary_fields_are_valid(self) -> CandidateWorkspaceOutputSummary:
        for value in (
            self.output_summary_id,
            self.task_packet_id,
            self.prompt_hash,
            self.coding_agent_profile,
            self.run_dir,
            self.workspace_path,
            self.command_template_hash,
            self.opencode_session_output_reference,
            self.opencode_session_output_hash,
        ):
            _non_empty_text(value)
        _non_empty_string_map(self.input_artifact_hashes, "input_artifact_hashes")
        _non_empty_string_map(self.output_hashes, "output_hashes")
        _non_empty_string_list(self.accepted_output_paths, "accepted_output_paths")
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        if self.redaction_status != "passed":
            raise ValueError("accepted workspace outputs require redaction_status='passed'")
        self.coding_agent_profile = _candidate_harness_profile(
            self.coding_agent_profile,
            runtime=self.candidate_harness_runtime,
            record_name="accepted workspace outputs",
        )
        _validate_candidate_harness_runtime_fields(self)
        if not self.validation_intent:
            raise ValueError("validation_intent must not be empty")

        required_paths = [
            self.candidate_module_path,
            self.candidate_metadata_path,
            self.run_log_path,
            self.file_hash_manifest_path,
        ]
        accepted = set(self.accepted_output_paths)
        for path in self.accepted_output_paths:
            _relative_artifact_path(path, "accepted_output_paths")
        for path in required_paths:
            _relative_artifact_path(path, "required workspace output")
            if path not in accepted:
                raise ValueError(f"required workspace output was not accepted: {path}")
            if path not in self.output_hashes:
                raise ValueError(f"required workspace output missing hash: {path}")
        return self


class OpenCodeRunRecord(BaseModel):
    """Result record for one candidate harness attempt."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_record_id: str
    manifest_id: str
    task_packet_id: str
    prompt_hash: str
    input_artifact_hashes: dict[str, str]
    coding_agent_profile: str
    run_dir: str
    workspace_path: str
    timeout_sec: int
    command_template_hash: str
    redaction_status: NatRedactionStatus
    status: OpenCodeRunStatus
    started_at: str
    completed_at: str
    exit_code: int | None = None
    timeout_exceeded: bool = False
    run_log_path: str
    file_hash_manifest_path: str
    opencode_session_output_reference: str
    opencode_session_output_hash: str
    validation_intent: dict[str, Any]
    accepted_output_paths: list[str] = Field(default_factory=list)
    output_hashes: dict[str, str] = Field(default_factory=dict)
    output_summary: CandidateWorkspaceOutputSummary | None = None
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    contract_diagnostics: list[ContractDiagnostic] = Field(default_factory=list)
    candidate_harness_runtime: CandidateHarnessRuntime = "opencode_legacy"
    agent_runtime: AgentRuntimeName | None = None
    graph_id: str | None = None
    thread_id: str | None = None
    run_id: str | None = None
    backend_routes_hash: str | None = None
    permission_profile_hash: str | None = None
    virtual_workspace: bool = False
    filesystem_tool_access: str | None = None

    @model_validator(mode="after")
    def run_record_fields_are_valid(self) -> OpenCodeRunRecord:
        for value in (
            self.run_record_id,
            self.manifest_id,
            self.task_packet_id,
            self.prompt_hash,
            self.coding_agent_profile,
            self.run_dir,
            self.workspace_path,
            self.command_template_hash,
            self.started_at,
            self.completed_at,
            self.run_log_path,
            self.file_hash_manifest_path,
            self.opencode_session_output_reference,
            self.opencode_session_output_hash,
        ):
            _non_empty_text(value)
        _non_empty_string_map(self.input_artifact_hashes, "input_artifact_hashes")
        if self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        self.coding_agent_profile = _candidate_harness_profile(
            self.coding_agent_profile,
            runtime=self.candidate_harness_runtime,
            record_name="candidate harness run records",
        )
        _validate_candidate_harness_runtime_fields(self)
        if not self.validation_intent:
            raise ValueError("validation_intent must not be empty")
        _relative_artifact_path(self.run_log_path, "run_log_path")
        _relative_artifact_path(self.file_hash_manifest_path, "file_hash_manifest_path")
        for path in self.accepted_output_paths:
            _relative_artifact_path(path, "accepted_output_paths")

        if self.status == "succeeded":
            if self.exit_code != 0:
                raise ValueError("succeeded OpenCode runs require exit_code=0")
            if self.timeout_exceeded:
                raise ValueError("succeeded OpenCode runs cannot exceed timeout")
            if self.redaction_status != "passed":
                raise ValueError("succeeded OpenCode runs require redaction_status='passed'")
            _non_empty_string_map(self.output_hashes, "output_hashes")
            _non_empty_string_list(self.accepted_output_paths, "accepted_output_paths")
            if self.output_summary is None:
                raise ValueError("succeeded OpenCode runs require output_summary")
            self._validate_output_summary_matches_run()
        elif self.failure_reason is None:
            raise ValueError("failed, timeout, and rejected OpenCode runs require failure_reason")
        return self

    def _validate_output_summary_matches_run(self) -> None:
        assert self.output_summary is not None
        comparable = (
            "task_packet_id",
            "prompt_hash",
            "input_artifact_hashes",
            "coding_agent_profile",
            "run_dir",
            "workspace_path",
            "timeout_sec",
            "command_template_hash",
            "redaction_status",
            "validation_intent",
            "accepted_output_paths",
            "output_hashes",
            "run_log_path",
            "file_hash_manifest_path",
            "opencode_session_output_reference",
            "opencode_session_output_hash",
            "candidate_harness_runtime",
            "agent_runtime",
            "graph_id",
            "thread_id",
            "run_id",
            "backend_routes_hash",
            "permission_profile_hash",
            "virtual_workspace",
            "filesystem_tool_access",
        )
        mismatched = [
            field
            for field in comparable
            if getattr(self, field) != getattr(self.output_summary, field)
        ]
        if mismatched:
            raise ValueError(f"output_summary does not match run record: {mismatched}")


def _candidate_harness_profile(
    value: str,
    *,
    runtime: CandidateHarnessRuntime,
    record_name: str,
) -> str:
    if runtime == "deep_agents":
        if value == RUNTIME_NEUTRAL_CODING_PROFILE:
            return value
        raise ValueError(
            f"{record_name} require coding_agent_profile="
            f"{RUNTIME_NEUTRAL_CODING_PROFILE!r} for Deep Agents candidate harness runs"
        )
    if value in {RUNTIME_NEUTRAL_CODING_PROFILE, OPENCODE_REQUIRED_CODING_PROFILE}:
        return OPENCODE_REQUIRED_CODING_PROFILE
    raise ValueError(
        f"{record_name} require coding_agent_profile="
        f"{OPENCODE_REQUIRED_CODING_PROFILE!r} or the runtime-neutral task-packet alias"
    )


def _validate_candidate_harness_runtime_fields(value: Any) -> None:
    runtime = getattr(value, "candidate_harness_runtime", "opencode_legacy")
    if runtime == "opencode_legacy":
        return
    if getattr(value, "agent_runtime", None) != "deep_agents":
        raise ValueError(
            "Deep Agents candidate harness artifacts require agent_runtime='deep_agents'"
        )
    if getattr(value, "virtual_workspace", False) is not True:
        raise ValueError("Deep Agents candidate harness artifacts require virtual_workspace=true")
    if getattr(value, "filesystem_tool_access", None) != "built_in_filesystem_only":
        raise ValueError(
            "Deep Agents candidate harness artifacts require built_in_filesystem_only access"
        )
    for field_name in ("graph_id", "backend_routes_hash", "permission_profile_hash"):
        field_value = getattr(value, field_name, None)
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError(f"Deep Agents candidate harness artifacts require {field_name}")


class ReviewRecord(BaseModel):
    """Pre-simulation review result for one candidate artifact."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    review_id: str
    created_at: str
    candidate_id: str
    task_packet_id: str
    review_status: ReviewRecordStatus
    check_results: dict[str, Any]
    failure_categories: list[FailureCategory] = Field(default_factory=list)
    candidate_metadata_complete: bool
    no_simulator_semantic_changes: bool
    no_evaluator_loopholes: bool
    no_hidden_seed_access: bool
    no_hidden_cpu_sync: bool
    side_effect_boundary_status: str
    reviewed_artifact_paths: dict[str, str]
    candidate_code_hash: str
    candidate_config_hash: str
    metadata_hash: str
    review_hash: str
    review_agent_profile: str = REQUIRED_REVIEW_AGENT_PROFILE
    static_findings: list[dict[str, Any]] = Field(default_factory=list)
    human_notes: str | None = None
    repair_recommendation: dict[str, Any] | None = None
    waiver_request_id: str | None = None

    @model_validator(mode="after")
    def required_text_is_not_empty(self) -> ReviewRecord:
        for value in (
            self.review_id,
            self.created_at,
            self.candidate_id,
            self.task_packet_id,
            self.side_effect_boundary_status,
            self.candidate_code_hash,
            self.candidate_config_hash,
            self.metadata_hash,
            self.review_hash,
            self.review_agent_profile,
        ):
            _non_empty_text(value)
        if self.review_agent_profile != REQUIRED_REVIEW_AGENT_PROFILE:
            raise ValueError(
                f"review records require review_agent_profile={REQUIRED_REVIEW_AGENT_PROFILE!r}"
            )
        return self


class EvaluationGateResult(BaseModel):
    """Structured result for one candidate evaluation gate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    gate_result_id: str
    candidate_id: str
    gate_name: str
    gate_kind: str
    status: GateResultStatus
    seed_split: str
    scenario: str
    primary_metric: str
    metrics: dict[str, float]
    component_kpis: dict[str, Any]
    baseline_comparisons: list[BaselineComparison] = Field(default_factory=list)
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    runtime_sec: float
    peak_memory_bytes: int
    hardware: dict[str, Any] = Field(default_factory=dict)
    artifact_paths: dict[str, str]
    gate_config_hash: str
    resolved_config_hash: str
    score_hash: str
    candidate_record_hash: str
    common_random_numbers: bool | None = None
    pareto_vector: dict[str, float] | None = None
    guardrail_results: dict[str, Any] | None = None
    reproducibility_check: dict[str, Any] | None = None
    statistical_notes: str | None = None
    escalation_decision: str | None = None

    @model_validator(mode="after")
    def required_text_and_numbers_are_valid(self) -> EvaluationGateResult:
        for value in (
            self.gate_result_id,
            self.candidate_id,
            self.gate_name,
            self.gate_kind,
            self.seed_split,
            self.scenario,
            self.primary_metric,
            self.gate_config_hash,
            self.resolved_config_hash,
            self.score_hash,
            self.candidate_record_hash,
        ):
            _non_empty_text(value)
        if self.runtime_sec < 0:
            raise ValueError("runtime_sec must be non-negative")
        if self.peak_memory_bytes < 0:
            raise ValueError("peak_memory_bytes must be non-negative")
        return self


class AnalysisReport(BaseModel):
    """Evidence-backed analysis artifact for one evaluated candidate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    analysis_report_id: str
    created_at: str
    candidate_id: str
    hypothesis: str
    implementation_summary: str
    mdp_effects_declaration: dict[str, Any]
    baseline_comparison: dict[str, Any]
    kpi_movement: dict[str, Any]
    statistical_reproducibility_notes: str
    guardrail_status: str
    runtime_memory: dict[str, Any]
    failure_modes: list[str] = Field(default_factory=list)
    scientific_diagnosis: dict[str, Any] = Field(default_factory=dict)
    mechanism_plausibility: str
    candidate_status: CandidateStatus
    credible_scientific_improvement: bool
    artifact_citations: list[str]
    analysis_hash: str
    input_score_hashes: dict[str, str]
    input_review_hash: str
    candidate_record_hash: str
    plots: list[str] = Field(default_factory=list)
    ablation_summary: dict[str, Any] | None = None
    review_feedback_summary: dict[str, Any] | None = None
    human_notes: str | None = None
    next_experiment_recommendations: list[str] = Field(default_factory=list)
    repair_recommendation: dict[str, Any] | None = None
    agent_analysis_notes: dict[str, Any] | None = None

    @model_validator(mode="after")
    def required_text_and_citations_are_valid(self) -> AnalysisReport:
        for value in (
            self.analysis_report_id,
            self.created_at,
            self.candidate_id,
            self.hypothesis,
            self.implementation_summary,
            self.statistical_reproducibility_notes,
            self.guardrail_status,
            self.mechanism_plausibility,
            self.analysis_hash,
            self.input_review_hash,
            self.candidate_record_hash,
        ):
            _non_empty_text(value)
        if not self.artifact_citations:
            raise ValueError("artifact_citations must not be empty")
        _assert_inventory_kpi_domain_keys(self.kpi_movement, "kpi_movement")
        return self


class SolutionDatabaseRecord(BaseModel):
    """Append-only memory record for every candidate attempt."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    solution_record_id: str
    candidate_id: str
    candidate_status: SolutionStatus
    family: str
    representation: str
    hypothesis: str
    idea_ids: list[str] = Field(default_factory=list)
    lineage: dict[str, Any]
    prompt_ids: list[str] = Field(default_factory=list)
    task_packet_id: str
    review_record_ids: list[str] = Field(default_factory=list)
    evaluation_gate_result_ids: list[str] = Field(default_factory=list)
    analysis_report_ids: list[str] = Field(default_factory=list)
    code_config_hashes: dict[str, str]
    artifact_paths: dict[str, str]
    seed_redacted_summary: dict[str, Any]
    diagnosis_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str
    record_hash: str
    failure_category: FailureCategory | None = None
    interesting_failure_tags: list[str] = Field(default_factory=list)
    repair_recommendation: dict[str, Any] | None = None
    pareto_rank: int | None = None
    diversity_niche: str | None = None
    promotion_review_id: str | None = None
    human_decision_id: str | None = None

    @model_validator(mode="after")
    def required_text_is_not_empty(self) -> SolutionDatabaseRecord:
        for value in (
            self.solution_record_id,
            self.candidate_id,
            self.family,
            self.representation,
            self.hypothesis,
            self.task_packet_id,
            self.created_at,
            self.updated_at,
            self.record_hash,
        ):
            _non_empty_text(value)
        if self.pareto_rank is not None and self.pareto_rank < 0:
            raise ValueError("pareto_rank must be non-negative when set")
        return self


class SelectorDecision(BaseModel):
    """Selector output that records why ideas or candidates were chosen."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    selector_decision_id: str
    created_at: str
    input_artifact_ids: list[str]
    candidate_pool_snapshot_id: str
    exploration_weight: float
    exploitation_weight: float
    selected_idea_ids: list[str] = Field(default_factory=list)
    selected_candidate_ids: list[str] = Field(default_factory=list)
    rationale: str
    diversity_coverage: dict[str, Any]
    pareto_context: dict[str, Any]
    near_miss_context: dict[str, Any]
    interesting_failure_context: dict[str, Any]
    user_preferences: dict[str, Any]
    next_actions: list[str]
    input_pool_hash: str
    decision_hash: str
    rejected_alternatives: list[str] = Field(default_factory=list)
    combination_plan_id: str | None = None
    ablation_plan: dict[str, Any] | None = None
    stop_condition_status: str | None = None

    @model_validator(mode="after")
    def required_text_weights_and_actions_are_valid(self) -> SelectorDecision:
        for value in (
            self.selector_decision_id,
            self.created_at,
            self.candidate_pool_snapshot_id,
            self.rationale,
            self.input_pool_hash,
            self.decision_hash,
        ):
            _non_empty_text(value)
        if not self.input_artifact_ids:
            raise ValueError("input_artifact_ids must not be empty")
        if not self.next_actions:
            raise ValueError("next_actions must not be empty")
        if self.exploration_weight < 0 or self.exploitation_weight < 0:
            raise ValueError("selector weights must be non-negative")
        if self.exploration_weight == 0 and self.exploitation_weight == 0:
            raise ValueError("at least one selector weight must be positive")
        return self


class NatTraceRecord(BaseModel):
    """Trace/audit record for one NAT orchestration action.

    NAT trace records are operational provenance. They do not define simulator
    truth, candidate scoring, seed policy, or business-objective ranking.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    trace_id: str
    agent_role: str
    model_profile: str | None = None
    endpoint_class: NatEndpointClass
    workflow_config_path: str
    function_name: str
    input_artifact_ids: list[str]
    output_artifact_ids: list[str] = Field(default_factory=list)
    proposed_command_or_task: str
    permissions: list[str]
    status: NatTraceStatus
    timestamp: str
    prompt_hash: str
    response_hash: str
    redaction_status: NatRedactionStatus
    telemetry: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def required_trace_fields_are_valid(self) -> NatTraceRecord:
        for value in (
            self.trace_id,
            self.agent_role,
            self.workflow_config_path,
            self.function_name,
            self.proposed_command_or_task,
            self.timestamp,
            self.prompt_hash,
            self.response_hash,
        ):
            _non_empty_text(value)
        if not self.input_artifact_ids:
            raise ValueError("input_artifact_ids must not be empty")
        if not self.permissions:
            raise ValueError("permissions must not be empty")
        return self


class AgentTraceRecord(BaseModel):
    """Runtime-neutral discovery agent trace record.

    Phase 1 records are emitted through the legacy NAT compatibility adapter.
    They are orchestration provenance only and do not define simulator truth,
    candidate scoring, seed policy, or business-objective ranking.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    trace_id: str
    agent_runtime: AgentRuntimeName = "nat_legacy"
    agent_role: str
    model_profile: str | None = None
    model_name: str | None = None
    endpoint_class: str
    workflow_config_path: str
    graph_id: str | None = None
    thread_id: str | None = None
    run_id: str | None = None
    tool_name: str
    input_artifact_ids: list[str]
    output_artifact_ids: list[str] = Field(default_factory=list)
    permissions: list[str]
    backend_routes_hash: str | None = None
    status: AgentTraceStatus
    started_at: str
    completed_at: str | None = None
    prompt_hash: str
    response_hash: str
    tool_call_hash: str
    redaction_status: NatRedactionStatus
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    telemetry: dict[str, Any] = Field(default_factory=dict)
    runtime_compatibility: AgentTraceCompatibility = "legacy_nat_adapter"
    legacy_trace_id: str | None = None
    legacy_function_name: str | None = None
    legacy_proposed_command_or_task: str | None = None

    @classmethod
    def from_nat_trace(cls, trace: NatTraceRecord) -> AgentTraceRecord:
        payload = trace.model_dump(mode="json")
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return cls(
            trace_id=trace.trace_id,
            agent_runtime="nat_legacy",
            agent_role=trace.agent_role,
            model_profile=trace.model_profile,
            model_name=trace.model_profile,
            endpoint_class=trace.endpoint_class,
            workflow_config_path=trace.workflow_config_path,
            tool_name=trace.function_name,
            input_artifact_ids=list(trace.input_artifact_ids),
            output_artifact_ids=list(trace.output_artifact_ids),
            permissions=list(trace.permissions),
            status=trace.status,
            started_at=trace.timestamp,
            completed_at=trace.timestamp,
            prompt_hash=trace.prompt_hash,
            response_hash=trace.response_hash,
            tool_call_hash=digest,
            redaction_status=trace.redaction_status,
            tool_calls=[
                {
                    "tool_name": trace.function_name,
                    "input_artifact_ids": list(trace.input_artifact_ids),
                    "output_artifact_ids": list(trace.output_artifact_ids),
                    "status": trace.status,
                }
            ],
            telemetry=dict(trace.telemetry),
            runtime_compatibility="legacy_nat_adapter",
            legacy_trace_id=trace.trace_id,
            legacy_function_name=trace.function_name,
            legacy_proposed_command_or_task=trace.proposed_command_or_task,
        )

    @property
    def function_name(self) -> str:
        """Legacy NAT function-name compatibility accessor."""
        return self.legacy_function_name or self.tool_name

    @property
    def proposed_command_or_task(self) -> str:
        """Legacy NAT command/task compatibility accessor."""
        return self.legacy_proposed_command_or_task or self.tool_name

    @property
    def timestamp(self) -> str:
        """Legacy NAT timestamp compatibility accessor."""
        return self.completed_at or self.started_at

    @model_validator(mode="after")
    def required_agent_trace_fields_are_valid(self) -> AgentTraceRecord:
        for value in (
            self.trace_id,
            self.agent_runtime,
            self.agent_role,
            self.endpoint_class,
            self.workflow_config_path,
            self.tool_name,
            self.status,
            self.started_at,
            self.prompt_hash,
            self.response_hash,
            self.tool_call_hash,
            self.redaction_status,
            self.runtime_compatibility,
        ):
            _non_empty_text(value)
        if not self.input_artifact_ids:
            raise ValueError("input_artifact_ids must not be empty")
        if not self.permissions:
            raise ValueError("permissions must not be empty")
        if self.status == "succeeded" and not self.completed_at:
            raise ValueError("completed_at must be set for succeeded agent traces")
        if self.agent_runtime == "nat_legacy":
            if self.runtime_compatibility != "legacy_nat_adapter":
                raise ValueError("nat_legacy traces must use legacy_nat_adapter compatibility")
            if self.legacy_function_name is None:
                raise ValueError("legacy_function_name must be set for nat_legacy traces")
            if self.legacy_proposed_command_or_task is None:
                raise ValueError(
                    "legacy_proposed_command_or_task must be set for nat_legacy traces"
                )
            _non_empty_text(self.legacy_function_name)
            _non_empty_text(self.legacy_proposed_command_or_task)
        if self.agent_runtime == "deep_agents":
            if self.runtime_compatibility != "native_deep_agents":
                raise ValueError("deep_agents traces must use native_deep_agents compatibility")
            if not self.backend_routes_hash:
                raise ValueError("deep_agents traces require backend_routes_hash")
            if not self.tool_calls:
                raise ValueError("deep_agents traces require at least one tool call")
        return self


class HumanDecisionRecord(BaseModel):
    """Explicit human accept/reject artifact for a retained candidate.

    The record is review provenance only. It does not approve simulator-modeling
    changes, merge code, or redefine promotion evidence requirements.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    human_decision_id: str
    created_at: str
    candidate_id: str
    decision: HumanDecision
    candidate_status: Literal["human_accepted", "human_rejected"]
    permission_state: Literal["explicit_human_decision"] = "explicit_human_decision"
    automation_generated: Literal[False] = False
    reviewer: str
    rationale: str
    input_artifact_ids: list[str]
    promotion_review_id: str | None = None
    analysis_report_ids: list[str] = Field(default_factory=list)
    solution_record_ids: list[str] = Field(default_factory=list)
    seed_redaction: dict[str, bool]
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    decision_hash: str

    @model_validator(mode="after")
    def required_decision_fields_are_valid(self) -> HumanDecisionRecord:
        for value in (
            self.human_decision_id,
            self.created_at,
            self.candidate_id,
            self.reviewer,
            self.rationale,
            self.decision_hash,
        ):
            _non_empty_text(value)
        if not self.input_artifact_ids:
            raise ValueError("input_artifact_ids must not be empty")
        expected_status = "human_accepted" if self.decision == "accepted" else "human_rejected"
        if self.candidate_status != expected_status:
            raise ValueError(
                f"candidate_status must be {expected_status!r} for decision {self.decision!r}"
            )
        return self


PromotionStatus = Literal["blocked", "needs_human_review"]
PromotionArtifactContractVersion = Literal["promotion_artifact_contract.v1"]
PromotionCriteriaStatus = Literal["passed", "blocked"]
PromotionApprovalStatus = Literal["not_approved", "human_review_pending"]


class PromotionFinding(BaseModel):
    """Promotion-specific gate finding observed during champion review drafting.

    Findings are review provenance only. They cannot approve a candidate, edit
    simulator semantics, or change scoring/promotion rules.
    """

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    category: str
    message: str


class PromotionEvidenceNode(BaseModel):
    """Review-facing summary of one experiment-tree evidence node."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    node_type: str
    status: str
    gate_name: str | None = None
    seed_split: str | None = None
    scenario: str | None = None
    command: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    baseline_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    kpi_guardrails: dict[str, Any] = Field(default_factory=dict)
    runtime_sec: float | None = None
    peak_memory_bytes: int | None = None
    failure_category: str | None = None
    failure_reason: str | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)


class PromotionSourceArtifactRef(BaseModel):
    """Hash-addressed source artifact used to produce a promotion package."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    path: str
    hash: str
    hash_basis: ContextHashBasis = "persisted_bytes"
    candidate_visible: Literal[False] = False

    @model_validator(mode="after")
    def source_ref_is_hash_addressed_and_run_relative(self) -> PromotionSourceArtifactRef:
        for value in (self.kind, self.path, self.hash):
            _non_empty_text(value)
        _relative_artifact_path(self.path, "source_artifact_refs.path")
        if len(self.hash) != 64 or any(char not in "0123456789abcdef" for char in self.hash):
            raise ValueError("source_artifact_refs.hash must be a lowercase sha256 hex digest")
        return self


class ChampionPromotionArtifact(BaseModel):
    """Champion review JSON written beside the human-readable PR draft.

    The artifact is review evidence only. Its presence does not approve a
    candidate, merge code, or redefine simulator/evaluator/promotion rules;
    explicit human decision is still required downstream.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    promotion_contract_version: PromotionArtifactContractVersion
    producer_state_hash: str
    producer_state_hash_basis: Literal["canonical_json"] = "canonical_json"
    status: PromotionStatus
    deterministic_status: PromotionStatus
    gate_execution_status: str
    promotion_criteria_status: PromotionCriteriaStatus
    approval_status: PromotionApprovalStatus
    human_review_required: Literal[True] = True
    human_decision_required: Literal[True] = True
    approval_authority: Literal["explicit_human_decision_only"] = "explicit_human_decision_only"
    automation_approval_allowed: Literal[False] = False
    candidate_node_id: str
    evaluator_candidate_id: str | None = None
    run_dir: str
    output_dir: str
    algorithm_summary: dict[str, Any]
    mdp_effects: dict[str, Any]
    seed_policy: dict[str, Any]
    kpi_decomposition: dict[str, float]
    baseline_comparisons: list[dict[str, Any]]
    runtime_memory: dict[str, Any]
    evidence: list[PromotionEvidenceNode]
    validation_commands: list[str]
    failure_modes: list[str]
    risks: list[str]
    drafting_prose: dict[str, str] = Field(default_factory=dict)
    promotion_findings: list[PromotionFinding] = Field(default_factory=list)
    blocker_findings: list[PromotionFinding] = Field(default_factory=list)
    selector_preflight: dict[str, Any]
    automated_review: dict[str, Any]
    source_artifacts: dict[str, str]
    source_artifact_refs: list[PromotionSourceArtifactRef]
    source_score_paths: list[str]
    kpi_deltas: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def review_package_cannot_approve_or_hide_errors(self) -> ChampionPromotionArtifact:
        if len(self.producer_state_hash) != 64 or any(
            char not in "0123456789abcdef" for char in self.producer_state_hash
        ):
            raise ValueError("producer_state_hash must be a lowercase sha256 hex digest")
        if self.status != self.deterministic_status:
            raise ValueError("status must match deterministic_status")
        if self.status == "needs_human_review" and any(
            finding.severity == "error" for finding in self.promotion_findings
        ):
            raise ValueError("needs_human_review packages cannot contain error promotion findings")
        if self.status == "needs_human_review":
            if self.promotion_criteria_status != "passed":
                raise ValueError(
                    "needs_human_review packages require promotion_criteria_status='passed'"
                )
            if self.approval_status != "human_review_pending":
                raise ValueError(
                    "needs_human_review packages require approval_status='human_review_pending'"
                )
        if self.status == "blocked":
            if self.promotion_criteria_status != "blocked":
                raise ValueError("blocked packages require promotion_criteria_status='blocked'")
            if self.approval_status != "not_approved":
                raise ValueError("blocked packages require approval_status='not_approved'")
        if [finding for finding in self.promotion_findings if finding.severity == "error"] != [
            finding for finding in self.blocker_findings if finding.severity == "error"
        ]:
            raise ValueError("blocker_findings must mirror error promotion_findings")
        if not self.selector_preflight:
            raise ValueError("selector_preflight must not be empty")
        if not self.source_artifact_refs:
            raise ValueError("source_artifact_refs must not be empty")
        if not self.source_score_paths:
            raise ValueError("source_score_paths must not be empty")
        for path in self.source_score_paths:
            _relative_artifact_path(path, "source_score_paths")
        return self


__all__ = [
    "AgentRuntimeName",
    "AgentTraceCompatibility",
    "AgentTraceRecord",
    "AgentTraceStatus",
    "AnalysisReport",
    "BaselineComparison",
    "BaselineEvidencePack",
    "CandidateBudgets",
    "CandidateGateBudget",
    "CandidateHarnessRuntime",
    "CandidateHashes",
    "CandidateImplementationProvenance",
    "CandidateLineage",
    "CandidateMetadata",
    "CandidateRecord",
    "CandidateStatus",
    "CandidateWorkspaceOutputSummary",
    "CatalogVisibility",
    "ChampionPromotionArtifact",
    "CodingTaskPacket",
    "ContextHashBasis",
    "ContractCheckDiagnostic",
    "ContractCheckRedaction",
    "ContractCheckReport",
    "ContractCheckStatus",
    "ContractCheckSummary",
    "ContractDiagnostic",
    "ContractDiagnosticClassificationImpact",
    "ContractDiagnosticSeverity",
    "DiscoveryCandidateEvidenceRef",
    "DiscoveryConsumerContract",
    "DiscoveryContextBudgetReport",
    "DiscoveryContextConsumer",
    "DiscoveryContextPack",
    "DiscoveryEvidencePack",
    "DiscoveryEvidenceSection",
    "DiscoveryIdeaCatalogEntry",
    "DiscoveryRedactionAudit",
    "DiscoveryScore",
    "DiscoveryScoreStatus",
    "DiscoverySourceArtifactRef",
    "EvaluationGateResult",
    "EvidenceSectionType",
    "FailureCategory",
    "FailureContextRedaction",
    "FailureDiagnosticKind",
    "FailureRepairContext",
    "FinalFindingsReport",
    "FinalReportArtifactRef",
    "FinalReportBaselineComparison",
    "FinalReportCandidateFinding",
    "FinalReportClassification",
    "FinalReportPromotionPackageStatus",
    "FinalReportRedactionAudit",
    "GateResult",
    "GateResultStatus",
    "GateStatus",
    "HumanDecision",
    "HumanDecisionRecord",
    "IdeaRecord",
    "IdeaStatus",
    "MDPDeclaration",
    "NatEndpointClass",
    "NatRedactionStatus",
    "NatTraceRecord",
    "NatTraceStatus",
    "OpenCodeJobManifest",
    "OpenCodeRunRecord",
    "OpenCodeRunStatus",
    "PreHandoffValidationReport",
    "PromotionEvidenceNode",
    "PromotionFinding",
    "PromotionPackageReportStatus",
    "PromotionSourceArtifactRef",
    "PromotionStatus",
    "ReviewRecord",
    "ReviewRecordStatus",
    "RuntimeHotPathContract",
    "SelectorDecision",
    "SolutionDatabaseRecord",
    "SolutionStatus",
    "Ts1NeuralImplementationContract",
    "Ts1NeuralRepresentationGuidance",
    "contract_diagnostic",
    "redact_contract_diagnostic",
    "redact_contract_diagnostic_text",
]
