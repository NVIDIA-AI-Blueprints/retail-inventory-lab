"""Discovery evaluator artifact models.

These models serialize the Phase 1 score JSON and candidate record artifacts.
They are evaluator-side provenance only; they do not define simulator
transition, reward, cost, feasibility, or KPI semantics.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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

CandidateStatus = Literal["passed", "failed"]
GateStatus = Literal["passed", "failed", "skipped"]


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
    """Minimum Phase 1 evaluator score JSON."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    candidate_id: str
    status: CandidateStatus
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
    candidates, and are rejected by Phase 2 metadata validation.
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
    """Normalized Phase 2 candidate metadata."""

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
    action_format: Literal["simulator_action", "raw_representation"] = "simulator_action"
    training_config: dict[str, Any] | None = None
    training_config_path: str | None = None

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
    hypothesis: str
    lineage: CandidateLineage = Field(default_factory=CandidateLineage)
    hashes: CandidateHashes
    mdp_declaration: dict[str, Any]
    allowed_imports: list[str]
    mutation_scope: list[str]
    budgets: CandidateBudgets
    expected_device: str | None = None
    training_config_snapshot: str | None = None
    checkpoint_path: str | None = None
    prompt_summary: str
    artifact_paths: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "BaselineComparison",
    "CandidateBudgets",
    "CandidateHashes",
    "CandidateLineage",
    "CandidateMetadata",
    "CandidateRecord",
    "CandidateStatus",
    "DiscoveryScore",
    "FailureCategory",
    "GateResult",
    "GateStatus",
    "MDPDeclaration",
]
