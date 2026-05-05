"""Discovery evaluator artifact models.

These models serialize the Phase 1 score JSON and candidate record artifacts.
They are evaluator-side provenance only; they do not define simulator
transition, reward, cost, feasibility, or KPI semantics.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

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


class CandidateRecord(BaseModel):
    """Minimum retained candidate record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    candidate_id: str
    family: str
    representation: str
    hypothesis: str
    lineage: CandidateLineage = Field(default_factory=CandidateLineage)
    hashes: CandidateHashes
    mdp_declaration: dict[str, Any]
    allowed_imports: list[str]
    mutation_scope: list[str]
    budgets: CandidateBudgets
    prompt_summary: str
    artifact_paths: dict[str, str] = Field(default_factory=dict)


__all__ = [
    "BaselineComparison",
    "CandidateBudgets",
    "CandidateHashes",
    "CandidateLineage",
    "CandidateRecord",
    "CandidateStatus",
    "DiscoveryScore",
    "FailureCategory",
    "GateResult",
    "GateStatus",
]
