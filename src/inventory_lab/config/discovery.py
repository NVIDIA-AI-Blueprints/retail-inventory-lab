"""Discovery configuration models.

Phase 0 only anchors the planned discovery schema. The evaluator, candidate
loader, and score/candidate-record serializers are implemented in later phases.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CandidateFamily = Literal[
    "direct_policy",
    "trainable_policy",
    "policy_representation",
    "reward_shaper",
    "curriculum",
    "analyzer",
    "bounded_optimizer",
]
SeedSplit = Literal["search", "validation", "promotion"]


class DiscoveryTargetConfig(BaseModel):
    """Target simulator scenario and metric for candidate evaluation."""

    model_config = ConfigDict(extra="forbid")

    scenario: str
    experiment: Path
    primary_metric: Literal["mean_total_cost"] = "mean_total_cost"


class DiscoveryCandidateConfig(BaseModel):
    """Candidate interface, import, and mutation boundaries."""

    model_config = ConfigDict(extra="forbid")

    family: CandidateFamily
    representations: list[str] = Field(default_factory=list)
    action_shape: str
    allowed_imports: list[str]
    mutation_scope: list[str]

    @field_validator("allowed_imports", "mutation_scope")
    @classmethod
    def non_empty_list(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("allowed_imports")
    @classmethod
    def imports_must_be_explicit(cls, value: list[str]) -> list[str]:
        forbidden = {"socket", "subprocess", "requests", "urllib", "multiprocessing"}
        found = sorted(forbidden.intersection(value))
        if found:
            raise ValueError(f"forbidden candidate import(s): {found}")
        return value


class DiscoverySeedsConfig(BaseModel):
    """Named seed bundles for search, validation, and hidden promotion."""

    model_config = ConfigDict(extra="forbid")

    search: Path
    validation: Path
    promotion: Path
    common_random_numbers: bool = True
    candidate_visible_splits: list[Literal["search", "validation"]] = Field(
        default_factory=lambda: ["search", "validation"]
    )


class DiscoveryGateBudgetConfig(BaseModel):
    """Per-gate runtime, memory, device, and rollout budget."""

    model_config = ConfigDict(extra="forbid")

    timeout_sec: int
    memory_bytes: int
    device: str
    num_envs: int | None = None
    episode_horizon: int | None = None
    target_wall_clock_sec: float | None = None

    @field_validator("timeout_sec")
    @classmethod
    def timeout_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"timeout_sec must be positive, got {value}")
        return value

    @field_validator("memory_bytes", "num_envs", "episode_horizon")
    @classmethod
    def non_negative_optional_int(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"budget value must be non-negative, got {value}")
        return value

    @field_validator("target_wall_clock_sec")
    @classmethod
    def wall_clock_positive(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError(f"target_wall_clock_sec must be positive, got {value}")
        return value


class DiscoveryGateConfig(BaseModel):
    """One evaluator gate in the discovery cascade."""

    model_config = ConfigDict(extra="forbid")

    name: str
    seed_split: SeedSplit
    budget: DiscoveryGateBudgetConfig


class DiscoveryConfig(BaseModel):
    """Top-level planned discovery config.

    Discovery configs describe evaluator behavior only. They may not redefine
    simulator transition, feasibility, cost, reward, KPI, graph, demand, or
    lead-time semantics.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    schema_version: Literal[1] = 1
    artifact_root: Path = Path("artifacts/discovery")
    trusted_external_artifact_store: bool = False
    target: DiscoveryTargetConfig
    candidate: DiscoveryCandidateConfig
    seeds: DiscoverySeedsConfig
    gates: list[DiscoveryGateConfig]
    notes: Any | None = None

    @field_validator("gates")
    @classmethod
    def gates_not_empty(cls, value: list[DiscoveryGateConfig]) -> list[DiscoveryGateConfig]:
        if not value:
            raise ValueError("gates must not be empty")
        return value

    @model_validator(mode="after")
    def artifact_root_stays_in_discovery(self) -> DiscoveryConfig:
        root = self.artifact_root.as_posix().rstrip("/")
        if self.trusted_external_artifact_store:
            return self
        if root != "artifacts/discovery" and not root.startswith("artifacts/discovery/"):
            raise ValueError(
                "artifact_root must stay under artifacts/discovery/ unless "
                "trusted_external_artifact_store is true"
            )
        return self


__all__ = [
    "CandidateFamily",
    "DiscoveryCandidateConfig",
    "DiscoveryConfig",
    "DiscoveryGateBudgetConfig",
    "DiscoveryGateConfig",
    "DiscoverySeedsConfig",
    "DiscoveryTargetConfig",
    "SeedSplit",
]
