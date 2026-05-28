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
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from inventory_lab.config.discovery import DiscoveryCandidateConfig

from .artifacts import DiscoveryArtifactStore, append_jsonl_artifact
from .constants import (
    OPENCODE_REQUIRED_CODING_PROFILE,
    REQUIRED_REVIEW_AGENT_PROFILE,
    RUNTIME_HOT_PATH_CONTRACT_FIELD,
    RUNTIME_HOT_PATH_REQUIRED_FIELDS,
)
from .models import (
    CandidateMetadata,
    ContextHashBasis,
    FailureCategory,
    NatEndpointClass,
    NatRedactionStatus,
    NatTraceRecord,
    NatTraceStatus,
    OpenCodeRunStatus,
    ReviewRecordStatus,
    RuntimeHotPathContract,
)
from .opencode_contract import (
    OPENCODE_CANDIDATE_METADATA_PATH,
    OPENCODE_CANDIDATE_MODULE_PATH,
    OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH,
    forbidden_opencode_prompt_path_references,
    missing_opencode_prompt_contract_tokens,
    opencode_allowed_output_paths,
    opencode_required_outputs,
)

NatTelemetryMode = Literal["metadata_only"]
NatStructuredOutputMode = Literal["guided_json", "json_schema"]
NatArtifactType = Literal["file", "directory"]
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
_FORBIDDEN_INVENTORY_SEMANTICS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # Backorder state is a real simulator-semantic violation: the inventory
        # simulator implements lost-sales-only dynamics, so a candidate cannot
        # introduce backorder bookkeeping without changing simulator truth.
        # Multi-agent / "agent" / cooperative-strategy lexical checks used to
        # live here too, but they over-rejected standard RL training vocabulary
        # (e.g. "PPO agent", "multi-agent PPO") inside `evaluation_plan` even
        # when the underlying MDP and action contract were unchanged. Removed
        # in favour of letting prompt + downstream review catch genuine
        # multi-agent-MDP framing drift.
        r"\bbackorders?\b",
    )
)
_OPENCODE_PROMPT_FORBIDDEN_META_PROMPT_PATTERNS = (
    re.compile(r"\bcandidate\s+prompt\s+generation\b"),
    re.compile(r"\bgenerat(?:e|ing)\s+(?:candidate\s+)?prompts?\b"),
    re.compile(r"\bgenerat(?:e|ing)\s+(?:up\s+to\s+\d+\s+)?candidate\s+plans?\b"),
    re.compile(r"\boutput\s+each\s+candidate\s+plan\b"),
    re.compile(r"\bwe\s+are\s+to\s+generate\s+(?:exactly\s+)?\d+\s+candidate\s+plans?\b"),
    re.compile(r"\boutput\s+each\s+candidate\s+prompt\b"),
    re.compile(r"\bproceed\s+to\s+generate\s+the\s+prompts?\b"),
)
_TASK_PACKET_REQUIRED_METADATA_FIELDS = (
    "family",
    "representation",
    "policy_search_representation",
    "hypothesis",
    "mdp_declaration",
    "allowed_imports",
    "mutation_scope",
    "device",
    "budgets",
)
_AGENT_PROFILE_METADATA_MARKERS = ("gpt-", "openai", "nvidia", "nemotron")


def _default_opencode_required_outputs() -> dict[str, str]:
    return opencode_required_outputs()


def _default_opencode_allowed_output_paths() -> list[str]:
    return opencode_allowed_output_paths()


def _default_opencode_validation_intent() -> dict[str, Any]:
    return {
        "review": "discover-review",
        "evaluation": "discover-evaluate",
        "authority": "repo_evaluator",
    }


def _candidate_action_shape(candidate_api_contract: Mapping[str, Any]) -> str:
    action_shape = candidate_api_contract.get("action_shape")
    if not isinstance(action_shape, str) or not action_shape.strip():
        raise ValueError("candidate_api_contract must include the simulator candidate action_shape")
    return action_shape.strip()


def _runtime_hot_path_contract(value: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    raw = value.get(RUNTIME_HOT_PATH_CONTRACT_FIELD)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must include {RUNTIME_HOT_PATH_CONTRACT_FIELD}")
    missing = sorted(set(RUNTIME_HOT_PATH_REQUIRED_FIELDS) - set(raw))
    if missing:
        raise ValueError(
            f"{field_name}.{RUNTIME_HOT_PATH_CONTRACT_FIELD} missing field(s): {missing}"
        )
    try:
        contract = RuntimeHotPathContract.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(
            f"{field_name}.{RUNTIME_HOT_PATH_CONTRACT_FIELD} is invalid: {_validation_summary(exc)}"
        ) from exc
    return contract.model_dump(mode="json")


def _candidate_metadata_template(value: Mapping[str, Any]) -> CandidateMetadata:
    try:
        metadata = CandidateMetadata.model_validate(value)
    except ValidationError as exc:
        raise ValueError(
            "candidate_metadata_template must validate as CandidateMetadata: "
            f"{_validation_summary(exc)}"
        ) from exc
    _reject_agent_profile_candidate_metadata(metadata)
    return metadata


def _reject_agent_profile_candidate_metadata(metadata: CandidateMetadata) -> None:
    for field_name in ("family", "representation", "policy_search_representation"):
        value = str(getattr(metadata, field_name)).strip().lower()
        if "/" in value or any(marker in value for marker in _AGENT_PROFILE_METADATA_MARKERS):
            raise ValueError(
                "candidate_metadata_template must describe an inventory candidate, "
                f"not an agent/model profile in {field_name}={value!r}"
            )


def _validation_summary(exc: ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc)}
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", exc))
    return f"{location}: {message}" if location else message


def _expected_workspace_output(value: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    workspace_outputs = value.get("workspace_outputs")
    if isinstance(workspace_outputs, Mapping):
        for key in keys:
            raw = workspace_outputs.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


class NatArtifactRef(BaseModel):
    """Explicit artifact reference passed between NAT workflow steps."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    artifact_kind: str
    path: str | None = None
    artifact_type: NatArtifactType = "file"
    candidate_visible: bool = True
    hash_basis: ContextHashBasis = "persisted_bytes"
    hash: str | None = None

    @model_validator(mode="after")
    def required_fields_are_valid(self) -> NatArtifactRef:
        self.artifact_id = _non_empty(self.artifact_id, "artifact_id")
        self.artifact_kind = _non_empty(self.artifact_kind, "artifact_kind")
        if self.path is not None:
            self.path = _artifact_path_text(self.path)
        if self.hash is not None:
            self.hash = _non_empty(self.hash, "artifact hash")
        return self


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
    max_total_chars: int = 8000

    @field_validator("max_chars", "max_total_chars")
    @classmethod
    def preview_budgets_are_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("redacted artifact preview budgets must be positive")
        return value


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
            "Short diversity bucket such as centralized_mlp, decentralized_mlp, or gnn_policy."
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
        return _reject_unsupported_inventory_semantics(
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
            _reject_unsupported_inventory_semantics(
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
        _reject_unsupported_inventory_semantics(value, "NAT idea proposal mapping")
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


class NatSelectorDecisionProposal(BaseModel):
    """LLM-authored selector content materialized into a ``SelectorDecision``.

    Mirrors the ``NatIdeaProposal`` → ``IdeaRecord`` boundary for ideas: the
    LLM provides only the deliberation content (which IDs were selected, why,
    and the evidence context it considered), while repo-owned audit metadata
    (``selector_decision_id``, ``created_at``, ``candidate_pool_snapshot_id``,
    ``input_pool_hash``, ``decision_hash``) is computed deterministically by
    ``nat_register._selector_decision_from_nat_payload``. Exposing this strict
    shape on ``NatSelectorDecisionInput`` is what makes the prompt schema
    visible to ``selector_agent`` and lets ``_build_step_payload``'s repair
    loop catch shape drift before it reaches the strict ``SelectorDecision``
    contract.
    """

    model_config = ConfigDict(extra="forbid")

    exploration_weight: float = Field(
        description=(
            "Non-negative weight on novelty / coverage when balancing the next "
            "candidate batch. ``exploration_weight`` and ``exploitation_weight`` "
            "must not both be zero."
        )
    )
    exploitation_weight: float = Field(
        description=(
            "Non-negative weight on exploiting the strongest existing evidence. "
            "Combined with ``exploration_weight`` to satisfy the ``SelectorDecision`` "
            "weight contract."
        )
    )
    selected_idea_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Idea IDs the selector chose for the next batch. Use the redacted "
            "artifact summary input; do not invent new idea IDs."
        ),
    )
    selected_candidate_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Candidate node IDs the selector chose. Empty when no prior "
            "evaluator candidates exist for this run."
        ),
    )
    rationale: str = Field(
        description=(
            "Concise non-empty explanation tying the selection back to "
            "redacted-artifact evidence (idea diversity, prior scores, near "
            "misses, interesting failures, user preferences)."
        )
    )
    diversity_coverage: dict[str, Any] = Field(
        description=(
            "Bucketed diversity summary observed in the inputs (e.g., counts "
            "by ``novelty_diversity_tag`` or representation family)."
        )
    )
    pareto_context: dict[str, Any] = Field(
        description=(
            "Pareto-frontier context for the candidates considered; empty "
            "mappings are allowed when no scored candidates are visible."
        )
    )
    near_miss_context: dict[str, Any] = Field(
        description="Near-miss candidate context derived from the redacted summaries."
    )
    interesting_failure_context: dict[str, Any] = Field(
        description=(
            "Interesting-failure context (categories, IDs) derived from the redacted summaries."
        )
    )
    user_preferences: dict[str, Any] = Field(
        description=(
            "Selector view of user preferences passed via the workflow input "
            "(prefer_tags, avoid_tags, interactive selection markers, …). "
            "Use ``{}`` when no preferences apply."
        )
    )
    next_actions: list[str] = Field(
        description=(
            "Non-empty ordered list of next workflow actions, e.g. "
            "``write_task_packet``, ``plan_combination_ablation``, "
            "``evaluate_combination``."
        )
    )
    rejected_alternatives: list[str] = Field(
        default_factory=list,
        description="Idea IDs visible in the inputs that were not selected.",
    )
    combination_plan_id: str | None = Field(
        default=None,
        description=(
            "Existing combination plan ID this decision targets, or ``null`` "
            "when no combination is in flight."
        ),
    )
    ablation_plan: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional ablation plan companion to the combination plan; "
            "``null`` when no ablation is required."
        ),
    )
    stop_condition_status: str | None = Field(
        default=None,
        description=("Optional discovery-loop stop signal (``continue``, ``blocked``, …)."),
    )

    @field_validator("rationale")
    @classmethod
    def rationale_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "selector rationale")

    @field_validator("next_actions")
    @classmethod
    def next_actions_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("next_actions must not be empty")
        return [_non_empty(item, "next_actions item") for item in value]

    @field_validator("selected_idea_ids", "selected_candidate_ids", "rejected_alternatives")
    @classmethod
    def id_lists_have_unique_non_empty_entries(cls, value: list[str]) -> list[str]:
        cleaned = [_non_empty(item, "selector ID list item") for item in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("selector ID lists must not contain duplicates")
        return cleaned

    @model_validator(mode="after")
    def weights_are_valid(self) -> NatSelectorDecisionProposal:
        if self.exploration_weight < 0 or self.exploitation_weight < 0:
            raise ValueError("selector weights must be non-negative")
        if self.exploration_weight == 0 and self.exploitation_weight == 0:
            raise ValueError("at least one selector weight must be positive")
        return self


class NatSelectorDecisionInput(NatToolInputBase):
    """Structured NAT input for selector decisions.

    ``selector_decision`` carries the strict ``NatSelectorDecisionProposal``
    LLM payload. Repo-owned audit fields (IDs, hashes, timestamps) are
    materialized in ``register_select_hypotheses``; the LLM never authors
    them. Typing this field as a Pydantic model (rather than ``dict[str, Any]``)
    is what surfaces the real selector contract in the prompt schema and lets
    ``_build_step_payload`` repair shape drift before it reaches the strict
    ``SelectorDecision`` artifact validator.
    """

    selector_decision: NatSelectorDecisionProposal


class NatSelectorDecisionOutput(BaseModel):
    """Structured NAT output after selector artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    selector_decision_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatPromptArtifactInput(NatToolInputBase):
    """Structured NAT input for prompt artifacts."""

    prompt_id: str = Field(description="Stable prompt artifact identifier.")
    prompt_markdown: str = Field(
        description=(
            "Concrete markdown prompt to hand directly to OpenCode for one candidate "
            "implementation. It must require candidate.py, candidate_metadata.json, "
            "CandidatePolicy, CANDIDATE_METADATA, task_packet.json, "
            "candidate_metadata_template.json, the reset(*, batch_size: int, "
            "device: str) API, the act(observation, context) API, "
            "that observation is a flat 2-D torch.Tensor, context.action_dim as "
            "the action-width source of truth, "
            "expected_outputs.required_metadata_fields metadata preservation, "
            "the config-sourced runtime_gpu_hot_path budget with "
            "budget_source=validated DiscoveryConfig.runtime_gpu_hot_path.budget, "
            "max_act_time_ratio, act_timing_warmup, act_timing_repeats, "
            "runtime_sync_policy, cuda_event, cpu_runtime_diagnostic, and "
            "gpu_synchronization_evidence semantics, and the torch.nn.Module-backed "
            "requirement for centralized_mlp, decentralized_mlp, and gnn_policy "
            "templates; it must not ask for candidate plans, generated prompts, "
            "or generic single-result JSON artifacts, and must not reference run-dir "
            "context, idea, candidate evidence, or artifacts/discovery paths."
        )
    )
    prompt_metadata: dict[str, Any] = Field(
        description="Compact prompt provenance and contract metadata; no full context dumps."
    )

    @field_validator("prompt_markdown")
    @classmethod
    def prompt_targets_opencode_candidate_outputs(cls, value: str) -> str:
        cleaned = _non_empty(value, "prompt_markdown")
        normalized = cleaned.replace("`", "").lower()
        missing = missing_opencode_prompt_contract_tokens(cleaned)
        if missing:
            raise ValueError(
                "prompt_markdown must target OpenCode candidate implementation "
                "and explicitly require candidate.py, candidate_metadata.json, "
                "CandidatePolicy, CANDIDATE_METADATA, task_packet.json, "
                "candidate_metadata_template.json, reset(*, batch_size: int, "
                "device: str), act(observation, context), "
                "the flat 2-D torch.Tensor observation contract, "
                "context.action_dim as the action-width source of truth, "
                "expected_outputs.required_metadata_fields metadata preservation, "
                "torch.nn.Module-backed neural policy handling, and the "
                "runtime_gpu_hot_path budget source, fields, plus CPU/CUDA evidence "
                "semantics; missing tokens: "
                f"{missing}"
            )
        if OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH in normalized:
            raise ValueError(
                "prompt_markdown must not reference forbidden generic JSON outputs; "
                "the candidate harness requires candidate.py and candidate_metadata.json"
            )
        forbidden_paths = forbidden_opencode_prompt_path_references(cleaned)
        if forbidden_paths:
            raise ValueError(
                "prompt_markdown must not reference candidate-invisible run-dir "
                "artifact paths; OpenCode may read only workspace-local "
                "task_packet.json, candidate_metadata_template.json, prompt.md, "
                "opencode.json, and allowlisted workspace outputs. Forbidden "
                f"path references: {forbidden_paths}"
            )
        for pattern in _OPENCODE_PROMPT_FORBIDDEN_META_PROMPT_PATTERNS:
            if pattern.search(normalized):
                raise ValueError(
                    "prompt_markdown must be the concrete candidate implementation "
                    "prompt for OpenCode, not a prompt-generation meta prompt"
                )
        return cleaned


class NatPromptArtifactOutput(BaseModel):
    """Structured NAT output after prompt artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    prompt_id: str
    prompt_hash: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatCodingTaskPacketProposal(BaseModel):
    """LLM-authored task-packet content materialized into a ``CodingTaskPacket``.

    Mirrors ``NatIdeaProposal`` / ``NatSelectorDecisionProposal`` for task
    packets: the LLM authors only the operational task content the workflow
    needs (prompt and idea references, evaluator plan, governance constraints,
    referenced input-artifact hashes), while repo-owned audit metadata
    (``task_packet_id``, ``created_at``, ``task_packet_hash``) is computed
    deterministically by
    ``nat_register._task_packet_from_nat_payload``. This keeps the prompt
    schema and ``_build_step_payload`` repair loop aligned with the actual
    LLM-author-able surface instead of asking the model to produce stable
    hashes, IDs, and budget reports alongside content.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(description="Prompt artifact ID this task packet executes against.")
    idea_ids: list[str] = Field(description="Non-empty list of idea IDs the packet implements.")
    selector_decision_id: str = Field(
        description="Selector decision ID that produced this packet's plan."
    )
    baseline_pack_id: str = Field(
        description="Baseline evidence pack ID anchoring evaluator comparisons."
    )
    allowed_mutation_surface: list[str] = Field(
        description=(
            "Non-empty list of candidate-local mutation surfaces (e.g., "
            "``candidate_policy``, ``candidate_config``). Must not include "
            "simulator, evaluator, reward, or graph surfaces."
        )
    )
    candidate_api_contract: dict[str, Any] = Field(
        description=(
            "API contract the candidate module must satisfy. Runtime hot-path "
            "budget fields are carried by evaluation_plan.runtime_hot_path_contract."
        )
    )
    candidate_metadata_template: dict[str, Any] = Field(
        description=(
            "Required candidate metadata fields and template values, including "
            "config-sourced preflight_budget and execution_budget gate contracts "
            "when present."
        )
    )
    expected_outputs: dict[str, Any] = Field(
        description="Expected candidate workspace outputs (files, metadata, logs)."
    )
    artifact_output_dir: str = Field(
        description=(
            "Run-dir-relative directory where the repo harness copies validated "
            "OpenCode workspace outputs."
        )
    )
    review_gate_requirements: dict[str, Any] = Field(
        description="Pre-simulation review checklist requirements for the candidate."
    )
    evaluation_plan: dict[str, Any] = Field(
        description=(
            "Evaluator plan (gate, seeds, baseline comparison) for the candidate, "
            "including runtime_hot_path_contract with budget_source=validated "
            "DiscoveryConfig.runtime_gpu_hot_path.budget, max_act_time_ratio, "
            "act_timing_warmup, act_timing_repeats, runtime_sync_policy, "
            "cuda_event, cpu_runtime_diagnostic, gpu_synchronization_evidence, "
            "and CPU timing is diagnostic only semantics."
        ),
    )
    governance_constraints: dict[str, Any] = Field(
        description="Governance constraints that the candidate must respect."
    )
    prompt_hash: str = Field(
        description=(
            "Stable hash of the referenced prompt artifact. References the "
            "input artifact; the LLM does not invent this value."
        )
    )
    input_artifact_hashes: dict[str, str] = Field(
        description=(
            "Mapping of input artifact paths to their stable hashes. References "
            "the previously written artifacts; the LLM does not invent these values."
        )
    )
    context_pack_ref: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Compact context-pack reference with context_pack_artifact_id, "
            "context_pack_id, context_pack_hash, selected idea IDs, and "
            "candidate evidence pack hashes. Do not copy idea_catalog or "
            "candidate_evidence payloads here."
        ),
    )
    context_pack_budget_report: dict[str, Any] = Field(
        default_factory=dict,
        description="Budget reports copied from the bounded context pack.",
    )
    contract_refs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Version/hash references for candidate_api_contract, "
            "governance_constraints, and evaluation_plan."
        ),
    )
    human_approval_id: str | None = Field(
        default=None,
        description="Explicit human-approval ID when present; ``null`` otherwise.",
    )
    coding_agent_profile: Literal[OPENCODE_REQUIRED_CODING_PROFILE] = Field(
        default=OPENCODE_REQUIRED_CODING_PROFILE,
        description=(
            "Required OpenCode coding agent profile. Must be exactly "
            f"{OPENCODE_REQUIRED_CODING_PROFILE!r}; do not use aliases, "
            "provider-shortened names, fallback models, or null."
        ),
    )
    repair_context: dict[str, Any] | None = Field(
        default=None,
        description="Optional repair context for retry attempts.",
    )
    ablation_plan_id: str | None = Field(
        default=None,
        description="Optional ablation plan ID this packet is tied to.",
    )
    combination_parent_ids: list[str] = Field(
        default_factory=list,
        description="Parent idea IDs when the packet realizes a combination plan.",
    )

    @field_validator(
        "prompt_id",
        "selector_decision_id",
        "baseline_pack_id",
        "artifact_output_dir",
        "prompt_hash",
    )
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "task packet text field")

    @field_validator("idea_ids", "allowed_mutation_surface")
    @classmethod
    def required_lists_are_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("task packet required lists must not be empty")
        return [_non_empty(item, "task packet list item") for item in value]

    @field_validator("input_artifact_hashes")
    @classmethod
    def input_artifact_hashes_are_not_empty(cls, value: dict[str, str]) -> dict[str, str]:
        if not value:
            raise ValueError("input_artifact_hashes must not be empty")
        return {
            _non_empty(key, "input_artifact_hashes key"): _non_empty(
                val, "input_artifact_hashes value"
            )
            for key, val in value.items()
        }

    @field_validator("candidate_api_contract", "evaluation_plan", "governance_constraints")
    @classmethod
    def contract_maps_are_not_empty(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("task packet contract maps must not be empty")
        _reject_unsupported_inventory_semantics(value, "task packet contract map")
        return value

    @field_validator("candidate_api_contract")
    @classmethod
    def candidate_api_contract_declares_action_shape(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        _candidate_action_shape(value)
        return value

    @field_validator("evaluation_plan")
    @classmethod
    def evaluation_plan_declares_runtime_contract(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        _runtime_hot_path_contract(value, "evaluation_plan")
        return value

    @field_validator("candidate_metadata_template")
    @classmethod
    def candidate_metadata_template_contains_required_fields(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        missing = [field for field in _TASK_PACKET_REQUIRED_METADATA_FIELDS if field not in value]
        if missing:
            raise ValueError(
                "candidate_metadata_template must include required CandidateMetadata "
                f"fields: {missing}"
            )
        _candidate_metadata_template(value)
        return value

    @field_validator("expected_outputs")
    @classmethod
    def expected_outputs_target_opencode_candidate_files(
        cls,
        value: dict[str, Any],
    ) -> dict[str, Any]:
        normalized = " ".join(_json_string_values(value)).lower()
        if OPENCODE_FORBIDDEN_GENERIC_OUTPUT_PATH in normalized:
            raise ValueError(
                "expected_outputs must not target forbidden generic JSON outputs; "
                "OpenCode implementation jobs require candidate.py and candidate_metadata.json"
            )
        candidate_file = _expected_workspace_output(
            value,
            "candidate_file",
            "candidate_module",
            "workspace_candidate_file",
        )
        metadata_file = _expected_workspace_output(
            value,
            "candidate_metadata_file",
            "candidate_metadata",
            "workspace_candidate_metadata_file",
        )
        if candidate_file != OPENCODE_CANDIDATE_MODULE_PATH:
            raise ValueError(
                "expected_outputs.candidate_file must be the OpenCode workspace "
                f"path {OPENCODE_CANDIDATE_MODULE_PATH!r}; accepted copies are "
                "recorded separately under accepted_artifacts_after_harness_copy"
            )
        if metadata_file != OPENCODE_CANDIDATE_METADATA_PATH:
            raise ValueError(
                "expected_outputs.candidate_metadata_file must be the OpenCode "
                f"workspace path {OPENCODE_CANDIDATE_METADATA_PATH!r}; accepted "
                "copies are recorded separately under accepted_artifacts_after_harness_copy"
            )
        missing = [
            token
            for token in (OPENCODE_CANDIDATE_MODULE_PATH, OPENCODE_CANDIDATE_METADATA_PATH)
            if token not in normalized
        ]
        if missing:
            raise ValueError(
                "expected_outputs must cite the OpenCode candidate workspace files "
                f"candidate.py and candidate_metadata.json; missing: {missing}"
            )
        return value

    @model_validator(mode="after")
    def candidate_contract_matches_evaluator_surface(self) -> NatCodingTaskPacketProposal:
        metadata = _candidate_metadata_template(self.candidate_metadata_template)
        action_shape = _candidate_action_shape(self.candidate_api_contract)
        try:
            DiscoveryCandidateConfig(
                family=metadata.family,
                representations=[metadata.representation],
                policy_search_representations=[metadata.policy_search_representation],
                implementation_mechanisms=[metadata.implementation_mechanism],
                action_formats=[metadata.action_format],
                action_shape=action_shape,
                allowed_imports=metadata.allowed_imports,
                mutation_scope=metadata.mutation_scope,
            )
        except ValidationError as exc:
            raise ValueError(
                "candidate_metadata_template must match the discovery candidate "
                f"contract: {_validation_summary(exc)}"
            ) from exc
        evaluation_hot_path = _runtime_hot_path_contract(
            self.evaluation_plan,
            "evaluation_plan",
        )
        del evaluation_hot_path
        return self


class NatTaskPacketInput(NatToolInputBase):
    """Structured NAT input for coding task packet artifacts.

    ``task_packet`` carries the strict ``NatCodingTaskPacketProposal`` LLM
    payload. Repo-owned audit fields (``task_packet_id``, ``created_at``,
    ``task_packet_hash``) and task-packet ``budget_report`` are materialized in
    ``register_write_task_packet`` via ``_task_packet_from_nat_payload``; the
    LLM never authors them. Typing this field as the proposal Pydantic model
    surfaces the real ``CodingTaskPacket`` contract in the prompt schema and lets
    ``_build_step_payload`` repair shape drift before it reaches the strict
    ``CodingTaskPacket`` artifact validator.
    """

    task_packet: NatCodingTaskPacketProposal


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
    required_outputs: dict[str, str] = Field(default_factory=_default_opencode_required_outputs)
    allowed_output_paths: list[str] = Field(default_factory=_default_opencode_allowed_output_paths)
    validation_intent: dict[str, Any] = Field(default_factory=_default_opencode_validation_intent)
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


class NatReviewRecordProposal(BaseModel):
    """LLM-authored review content materialized into a ``ReviewRecord``.

    Mirrors the proposal pattern used for ideas, selectors, and task packets:
    the LLM authors the review judgement and the candidate-input hashes it
    relied on, while repo-owned audit fields (``review_id``, ``created_at``,
    ``review_hash``) are computed deterministically by
    ``nat_register._review_record_from_nat_payload``. This keeps the prompt
    schema and ``_build_step_payload`` repair loop aligned with the actual
    LLM-author-able surface.
    """

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(description="Candidate ID under review.")
    task_packet_id: str = Field(description="Task packet that produced the candidate.")
    review_status: ReviewRecordStatus = Field(description="Review verdict.")
    check_results: dict[str, Any] = Field(
        description="Per-check results from the review (static scan, metadata, etc.)."
    )
    failure_categories: list[FailureCategory] = Field(
        default_factory=list,
        description="Failure categories observed during review.",
    )
    candidate_metadata_complete: bool
    no_simulator_semantic_changes: bool
    no_evaluator_loopholes: bool
    no_hidden_seed_access: bool
    no_hidden_cpu_sync: bool
    side_effect_boundary_status: str = Field(
        description="Side-effect boundary check status (e.g., ``passed``, ``failed``)."
    )
    reviewed_artifact_paths: dict[str, str] = Field(
        description="Mapping of reviewed artifact roles to repo-relative paths."
    )
    candidate_code_hash: str = Field(
        description="Stable hash of the reviewed candidate code artifact."
    )
    candidate_config_hash: str = Field(
        description="Stable hash of the reviewed candidate config artifact."
    )
    metadata_hash: str = Field(
        description="Stable hash of the reviewed candidate metadata artifact."
    )
    review_agent_profile: str = Field(
        default=REQUIRED_REVIEW_AGENT_PROFILE,
        description=(f"Review agent model profile. Must equal {REQUIRED_REVIEW_AGENT_PROFILE!r}."),
    )
    static_findings: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Static-scan findings included in the review.",
    )
    human_notes: str | None = None
    repair_recommendation: dict[str, Any] | None = None
    waiver_request_id: str | None = None

    @field_validator(
        "candidate_id",
        "task_packet_id",
        "side_effect_boundary_status",
        "candidate_code_hash",
        "candidate_config_hash",
        "metadata_hash",
        "review_agent_profile",
    )
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "review record text field")

    @field_validator("review_agent_profile")
    @classmethod
    def review_agent_profile_is_pinned(cls, value: str) -> str:
        if value != REQUIRED_REVIEW_AGENT_PROFILE:
            raise ValueError(
                f"review records require review_agent_profile={REQUIRED_REVIEW_AGENT_PROFILE!r}"
            )
        return value


class NatReviewRecordInput(NatToolInputBase):
    """Structured NAT input for code review artifacts.

    ``review_record`` carries the strict ``NatReviewRecordProposal`` LLM
    payload. Repo-owned audit fields (``review_id``, ``created_at``,
    ``review_hash``) are materialized in ``register_write_review_record`` via
    ``_review_record_from_nat_payload``; the LLM never authors them.
    """

    review_record: NatReviewRecordProposal


class NatReviewRecordOutput(BaseModel):
    """Structured NAT output after review artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    review_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatEvaluationCommandIntent(BaseModel):
    """Strict evaluator command-intent artifact written by ``schedule_evaluation_command``.

    The intent is operational provenance only: the agent declares which
    repo-owned evaluator command will be invoked (``discover-evaluate``) and
    against which candidate. The intent must not redefine simulator,
    evaluator, scoring, or seed semantics; the repo evaluator remains the
    sole authority for those.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    command_name: Literal["discover-evaluate"]
    discovery_config_path: str
    candidate_id_or_path: str
    candidate_record_artifact_id: str
    selector_decision_artifact_id: str
    rationale: str
    additional_args: list[str] = Field(default_factory=list)
    authority: Literal["repo_evaluator"] = "repo_evaluator"

    @field_validator(
        "discovery_config_path",
        "candidate_id_or_path",
        "candidate_record_artifact_id",
        "selector_decision_artifact_id",
        "rationale",
    )
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "evaluator command intent text field")


class NatEvaluationIntentInput(NatToolInputBase):
    """Structured NAT input for evaluation command intent artifacts.

    ``command_intent`` is typed as the strict ``NatEvaluationCommandIntent``
    model so the LLM receives the full contract in the prompt schema and the
    repair loop can catch shape drift upfront instead of letting an opaque
    dict escape into the persisted ``evaluation/command_intent.json``
    artifact.
    """

    command_intent: NatEvaluationCommandIntent


class NatEvaluationIntentOutput(BaseModel):
    """Structured NAT output after evaluation command intent is recorded."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatAnalysisReportProposal(BaseModel):
    """LLM-authored analysis prose folded into a repo-owned ``AnalysisReport``.

    The LLM is not an authority for deterministic analysis fields. It may only
    provide prose, risk wording, and mechanism interpretation. Repo code
    reconstructs candidate status, baseline comparison, KPI movement, score
    hashes, candidate-record hash, and credible-improvement flags from
    evaluator/review/experiment-tree artifacts.
    """

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(description="Candidate the analysis pertains to.")
    prose_summary: str = Field(
        description=(
            "Short prose-only interpretation of the candidate attempt. Do not "
            "state deterministic status, baseline truth, KPI movement, hashes, "
            "promotion eligibility, or approval flags."
        )
    )
    mechanism_interpretation: str = Field(
        description=(
            "Mechanism interpretation in inventory-control terms. This must not "
            "override evaluator scores or claim simulator KPI movement."
        )
    )
    risk_wording: list[str] = Field(
        default_factory=list,
        description=(
            "Optional prose-only risk wording. These items are narrative notes, "
            "not deterministic findings or promotion blockers."
        ),
    )

    @field_validator("candidate_id", "prose_summary", "mechanism_interpretation")
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "analysis report text field")

    @field_validator("risk_wording")
    @classmethod
    def risk_wording_items_are_not_empty(cls, value: list[str]) -> list[str]:
        return [_non_empty(item, "analysis risk wording") for item in value]


class NatAnalysisReportInput(NatToolInputBase):
    """Structured NAT input for analysis report artifacts.

    ``analysis_report`` carries the strict ``NatAnalysisReportProposal`` LLM
    payload. Repo-owned audit fields (``analysis_report_id``, ``created_at``,
    ``analysis_hash``) are materialized in ``register_write_analysis_report``
    via ``_analysis_report_from_nat_payload``; the LLM never authors them.
    """

    analysis_report: NatAnalysisReportProposal


class NatAnalysisReportOutput(BaseModel):
    """Structured NAT output after analysis artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    analysis_report_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatPromotionDraftProse(BaseModel):
    """LLM-authored prose for promotion drafting.

    Deterministic promotion state, status, approval flags, findings, seed
    policy, evidence, and source artifact lists are repo-owned. NAT may only
    draft human-readable prose that is folded into final artifacts after repo
    reconstruction and redaction validation.
    """

    model_config = ConfigDict(extra="forbid")

    review_summary: str = Field(description="Concise prose summary for human reviewers.")
    risk_wording: list[str] = Field(
        default_factory=list,
        description="Optional prose-only risk wording suggested for reviewers.",
    )
    pr_body_markdown: str = Field(
        description=(
            "Draft markdown prose. Repo code will wrap this with deterministic "
            "status, evidence, seed-policy, and artifact sections."
        )
    )

    @field_validator("review_summary", "pr_body_markdown")
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "promotion draft prose field")

    @field_validator("risk_wording")
    @classmethod
    def risk_wording_items_are_not_empty(cls, value: list[str]) -> list[str]:
        return [_non_empty(item, "promotion draft risk wording") for item in value]


class NatPromotionDraftInput(NatToolInputBase):
    """Structured NAT input for promotion draft artifacts.

    ``draft`` carries the only LLM-authored promotion content. Repo code owns
    final ``champion_review.json`` reconstruction, deterministic status,
    approval flags, promotion findings, seed policy, source artifacts, and
    candidate eligibility.
    """

    draft: NatPromotionDraftProse
    output_dir: str | None = None


class NatPromotionDraftOutput(BaseModel):
    """Structured NAT output after promotion draft artifacts are written."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    promotion_review_id: str
    output_artifact_ids: list[str]
    redaction_status: NatRedactionStatus


class NatTraceRecordProposal(BaseModel):
    """LLM-authored trace content materialized into a ``NatTraceRecord``.

    Mirrors the other Nat proposal models: the LLM authors only the
    operational trace context (agent role, function name, workflow config
    path, artifact IDs, proposed command, permissions, status, telemetry),
    while repo-owned audit fields (``trace_id``, ``timestamp``,
    ``prompt_hash``, ``response_hash``) are computed deterministically by
    ``nat_register._trace_record_from_nat_payload``. The production runner
    uses ``create_nat_trace_record`` directly; this path remains available
    for direct NAT-callable trace writes.
    """

    model_config = ConfigDict(extra="forbid")

    agent_role: str = Field(description="NAT workflow agent role recording the trace.")
    model_profile: str | None = None
    endpoint_class: NatEndpointClass = Field(description="Endpoint class for the model profile.")
    workflow_config_path: str = Field(
        description="Workflow config path the trace was recorded under."
    )
    function_name: str = Field(description="NAT function name the trace covers.")
    input_artifact_ids: list[str] = Field(
        description="Non-empty input artifact IDs referenced by the traced step."
    )
    output_artifact_ids: list[str] = Field(default_factory=list)
    proposed_command_or_task: str = Field(
        description="Proposed command or task the traced step executed."
    )
    permissions: list[str] = Field(
        description="Non-empty permissions granted to the traced function call."
    )
    status: NatTraceStatus = Field(description="Trace status (e.g., succeeded, failed, planned).")
    redaction_status: NatRedactionStatus = Field(
        default="passed",
        description="Redaction status of the traced step.",
    )
    telemetry: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "agent_role",
        "workflow_config_path",
        "function_name",
        "proposed_command_or_task",
    )
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        return _non_empty(value, "trace record text field")

    @field_validator("input_artifact_ids", "permissions")
    @classmethod
    def required_lists_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("trace record required lists must not be empty")
        return [_non_empty(item, "trace record list item") for item in value]


class NatTraceWriteInput(NatToolInputBase):
    """Structured NAT input for writing a trace record.

    ``trace_record`` carries the strict ``NatTraceRecordProposal`` LLM
    payload. Repo-owned audit fields (``trace_id``, ``timestamp``,
    ``prompt_hash``, ``response_hash``) are materialized in
    ``register_write_nat_trace`` via ``_trace_record_from_nat_payload``; the
    LLM never authors them.
    """

    trace_record: NatTraceRecordProposal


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
        NatSelectorDecisionProposal,
        NatSelectorDecisionInput,
        NatSelectorDecisionOutput,
        NatPromptArtifactInput,
        NatPromptArtifactOutput,
        NatCodingTaskPacketProposal,
        NatTaskPacketInput,
        NatTaskPacketOutput,
        NatOpenCodeJobManifestInput,
        NatOpenCodeJobManifestOutput,
        NatOpenCodeHarnessResultInput,
        NatOpenCodeHarnessResultOutput,
        NatReviewRecordProposal,
        NatReviewRecordInput,
        NatReviewRecordOutput,
        NatEvaluationIntentInput,
        NatEvaluationIntentOutput,
        NatAnalysisReportProposal,
        NatAnalysisReportInput,
        NatAnalysisReportOutput,
        NatPromotionDraftProse,
        NatPromotionDraftInput,
        NatPromotionDraftOutput,
        NatTraceRecordProposal,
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
        if self.structured_output == "guided_json" and self.endpoint_class not in {
            "nvidia_inference_api",
            "nim",
        }:
            raise ValueError("guided_json structured_output requires nvidia_inference_api or nim")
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
    max_total_chars: int | None = 8000,
) -> list[dict[str, Any]]:
    """Read artifact previews with hidden promotion seed/path redaction."""
    artifact_refs = [
        NatArtifactRef(
            artifact_id=str(artifact_path),
            artifact_kind="artifact",
            path=str(artifact_path),
            artifact_type="file",
            candidate_visible=True,
            hash_basis="persisted_bytes",
        )
        for artifact_path in artifact_paths
    ]
    return read_redacted_artifact_refs(
        store,
        artifact_refs,
        hidden_seed_ids=hidden_seed_ids,
        max_chars=max_chars,
        max_total_chars=max_total_chars,
    )


def read_redacted_artifact_refs(
    store: DiscoveryArtifactStore,
    artifact_refs: Sequence[NatArtifactRef],
    *,
    hidden_seed_ids: Iterable[int],
    max_chars: int = 1200,
    max_total_chars: int | None = 8000,
) -> list[dict[str, Any]]:
    """Read typed artifact previews after file and hash validation."""
    summaries: list[dict[str, Any]] = []
    seed_tokens = [str(seed_id) for seed_id in hidden_seed_ids]
    remaining_total = max_total_chars
    total_artifacts = len(artifact_refs)
    for idx, artifact in enumerate(artifact_refs):
        artifact_path = artifact.path or artifact.artifact_id
        path = _validated_readable_file_artifact_path(store, artifact)
        artifact_hash = _file_sha256(path)
        text = path.read_text(encoding="utf-8")
        redacted_artifact_id = _redact_hidden_text(str(artifact_path), seed_tokens)
        redacted_path = _redact_hidden_text(str(path), seed_tokens)
        redacted_text = _redact_hidden_text(text, seed_tokens)
        if remaining_total is None:
            preview_budget = max_chars
        else:
            remaining_artifacts = max(1, total_artifacts - idx)
            if remaining_total <= 0:
                preview_budget = 0
            else:
                preview_budget = min(
                    max_chars,
                    max(1, remaining_total // remaining_artifacts),
                    remaining_total,
                )
            remaining_total = max(0, remaining_total - preview_budget)
        content_preview = redacted_text[:preview_budget]
        summaries.append(
            {
                "artifact_id": redacted_artifact_id,
                "artifact_kind": artifact.artifact_kind,
                "artifact_type": artifact.artifact_type,
                "path": redacted_path,
                "candidate_visible": artifact.candidate_visible,
                "hash_basis": artifact.hash_basis,
                "hash": artifact_hash,
                "redacted": (
                    redacted_artifact_id != str(artifact_path)
                    or redacted_path != str(path)
                    or redacted_text != text
                ),
                "content_preview": content_preview,
                "content_truncated": len(content_preview) < len(redacted_text),
                "preview_char_budget": preview_budget,
            }
        )
    return summaries


def _validated_readable_file_artifact_path(
    store: DiscoveryArtifactStore,
    artifact: NatArtifactRef,
) -> Path:
    artifact_path = artifact.path or artifact.artifact_id
    if artifact.artifact_type != "file":
        raise ValueError(
            f"NAT input artifact must be a readable file, got {artifact.artifact_type}: "
            f"{artifact.artifact_id}"
        )
    path = store.path_for(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"NAT input artifact is missing: {artifact_path}")
    if path.is_dir():
        raise IsADirectoryError(f"NAT input artifact is a directory: {artifact_path}")
    if not path.is_file():
        raise ValueError(f"NAT input artifact is not a regular file: {artifact_path}")
    if artifact.hash is not None:
        actual_hash = _file_sha256(path)
        if actual_hash != artifact.hash:
            raise ValueError(
                f"NAT input artifact hash mismatch for {artifact.artifact_id}: "
                f"expected {artifact.hash}, got {actual_hash}"
            )
    return path


def resolve_hidden_seed_ids_for_nat_payload(
    run_dir: Path,
    input_artifacts: Sequence[NatArtifactRef] = (),
) -> list[int]:
    """Resolve hidden promotion seeds from trusted NAT/runtime context.

    The IDs are used only for local redaction and seed-leak scans. They are not
    sourced from agent-authored text and are not returned to the NAT workflow.
    """
    artifact_seeds = _hidden_seed_ids_from_nat_artifacts(run_dir, input_artifacts)
    env_seeds = _hidden_seed_ids_from_env()
    if artifact_seeds:
        if env_seeds is not None:
            _assert_hidden_seed_sources_match(env_seeds, artifact_seeds)
        return artifact_seeds
    return env_seeds or []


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


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_unsupported_inventory_semantics(value: Any, field_name: str) -> Any:
    if isinstance(value, str):
        for pattern in _FORBIDDEN_INVENTORY_SEMANTICS:
            if pattern.search(value):
                raise ValueError(
                    f"{field_name} must not introduce inventory dynamics the "
                    "simulator does not support (e.g. backorder state); the "
                    "simulator implements lost-sales-only semantics"
                )
        return value
    if isinstance(value, Mapping):
        for item in value.values():
            _reject_unsupported_inventory_semantics(item, field_name)
    elif isinstance(value, Sequence) and not isinstance(value, str):
        for item in value:
            _reject_unsupported_inventory_semantics(item, field_name)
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


def _hidden_seed_ids_from_nat_artifacts(
    run_dir: Path,
    input_artifacts: Sequence[NatArtifactRef],
) -> list[int]:
    summary_seeds = _hidden_seed_ids_from_run_summary(run_dir)
    if summary_seeds:
        return summary_seeds

    resolved_config = run_dir / "resolved_discovery_config.json"
    resolved_seeds = _hidden_seed_ids_from_discovery_config_file(resolved_config)
    if resolved_seeds:
        return resolved_seeds

    return _hidden_seed_ids_from_input_artifacts(run_dir, input_artifacts)


def _assert_hidden_seed_sources_match(env_seeds: list[int], artifact_seeds: list[int]) -> None:
    if sorted(env_seeds) != sorted(artifact_seeds):
        raise ValueError(
            f"{NAT_HIDDEN_SEED_IDS_ENV} does not match hidden promotion seeds "
            "resolved from run artifacts"
        )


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


def _json_string_values(payload: Any) -> list[str]:
    values: list[str] = []
    if isinstance(payload, str):
        values.append(payload)
    elif isinstance(payload, Mapping):
        for key, value in payload.items():
            values.extend(_json_string_values(key))
            values.extend(_json_string_values(value))
    elif isinstance(payload, Sequence) and not isinstance(payload, (bytes, bytearray)):
        for value in payload:
            values.extend(_json_string_values(value))
    return values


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
    "NatAnalysisReportProposal",
    "NatArtifactRef",
    "NatArtifactType",
    "NatCodingTaskPacketProposal",
    "NatEvaluationCommandIntent",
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
    "NatPromotionDraftProse",
    "NatPromptArtifactInput",
    "NatPromptArtifactOutput",
    "NatReadRedactedArtifactsInput",
    "NatRedactedArtifactsOutput",
    "NatRegisteredFunction",
    "NatReviewRecordInput",
    "NatReviewRecordOutput",
    "NatReviewRecordProposal",
    "NatSelectorDecisionInput",
    "NatSelectorDecisionOutput",
    "NatSelectorDecisionProposal",
    "NatStructuredOutputMode",
    "NatTaskPacketInput",
    "NatTaskPacketOutput",
    "NatTelemetryMode",
    "NatToolInputBase",
    "NatTraceRecordProposal",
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
    "read_redacted_artifact_refs",
    "read_redacted_artifacts",
    "registered_nat_functions",
    "resolve_hidden_seed_ids_for_nat_payload",
    "validate_nat_permissions",
    "validate_registered_nat_functions",
    "write_nat_trace_record",
]
