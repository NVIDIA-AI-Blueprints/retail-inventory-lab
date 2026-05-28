"""Discovery configuration models.

These configs define evaluator behavior, candidate boundaries, seed splits,
gate budgets, and artifact roots for offline discovery.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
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
CandidateActionFormat = Literal["simulator_action", "raw_representation"]
CandidateImplementationMechanism = Literal[
    "builtin_policy",
    "manual_candidate",
    "opencode_candidate",
    "trainable_module",
    "trained_checkpoint",
    "bounded_optimizer",
    "smoke_template",
    "action_scale_probe",
]
SeedSplit = Literal["search", "validation", "promotion"]
CandidateVisibleSplit = Literal["search", "validation"]
DiscoveryGateKind = Literal[
    "static_scan",
    "toy_invariant_rollout",
    "baseline_smoke",
    "runtime_gpu_hot_path",
    "ts1_search_ranking",
    "ts1_validation_ranking",
    "ts2_scaled_ranking",
    "held_out_promotion",
    "champion_bakeoff",
]
AutomationLevel = Literal["manual", "assisted", "adaptive"]
GateExecutionMode = Literal["cascade", "single_gate"]
TrainableEvidenceTier = Literal["smoke", "ranking", "promotion"]
RuntimeSyncPolicy = Literal["cpu_diagnostic", "cuda_required"]
Ts1ClaimMode = Literal["interface_only", "representation_ranking"]
BaselineEvidenceTier = Literal["smoke", "ranking", "promotion"]
AgentRuntimeName = Literal["nat_legacy"]

_PROMOTION_PERMISSION_FIELDS = (
    "allow_hidden_promotion_gates",
    "allow_pr_creation",
    "allow_champion_status",
    "allow_human_decision_synthesis",
)


def _default_pareto_metrics() -> list[str]:
    return [
        "mean_total_cost",
        "std_total_cost",
        "fill_rate",
        "service_level",
        "lost_sales",
        "inventory_turns",
        "working_capital",
        "runtime_sec",
        "peak_memory_bytes",
        "var_95",
        "cvar_95",
    ]


def _default_lower_is_better_metrics() -> list[str]:
    return [
        "mean_total_cost",
        "std_total_cost",
        "lost_sales",
        "working_capital",
        "runtime_sec",
        "peak_memory_bytes",
        "var_95",
        "cvar_95",
        "variance_total_cost",
        "complexity",
    ]


def _default_higher_is_better_metrics() -> list[str]:
    return ["fill_rate", "service_level", "inventory_turns", "maintainability"]


def _default_expensive_gate_kinds() -> list[DiscoveryGateKind]:
    return [
        "ts1_validation_ranking",
        "ts2_scaled_ranking",
        "held_out_promotion",
        "champion_bakeoff",
    ]


def _default_context_budgets() -> dict[str, DiscoveryContextBudgetConfig]:
    return {
        "idea_catalog": DiscoveryContextBudgetConfig(
            max_items=24,
            max_chars_per_item=1200,
            max_total_chars=12000,
            max_bytes=64 * 1024,
        ),
        "candidate_evidence": DiscoveryContextBudgetConfig(
            max_items=32,
            max_chars_per_item=1500,
            max_total_chars=20000,
            max_bytes=96 * 1024,
        ),
        "analysis_findings": DiscoveryContextBudgetConfig(
            max_items=16,
            max_chars_per_item=1500,
            max_total_chars=12000,
            max_bytes=64 * 1024,
        ),
        "recent_attempts": DiscoveryContextBudgetConfig(
            max_items=16,
            max_chars_per_item=1000,
            max_total_chars=8000,
            max_bytes=48 * 1024,
        ),
        "prompt_markdown": DiscoveryContextBudgetConfig(
            max_items=16,
            max_chars_per_item=1500,
            max_total_chars=12000,
            max_bytes=48 * 1024,
        ),
        "prompt_metadata": DiscoveryContextBudgetConfig(
            max_items=16,
            max_chars_per_item=1200,
            max_total_chars=8000,
            max_bytes=48 * 1024,
        ),
        "task_packet": DiscoveryContextBudgetConfig(
            max_items=16,
            max_chars_per_item=1500,
            max_total_chars=16000,
            max_bytes=64 * 1024,
        ),
    }


_ACTION_SHAPE_RE = re.compile(r"^\(B,\s*(?P<action_dim>\d+|\|F\|)\)$")
_KNOWN_ACTION_DIMS = {
    "baseline_structure": 37,
    "test_structure_1": 375,
    "test_structure_2": 7740,
}
_NEURAL_POLICY_REPRESENTATIONS = frozenset({"centralized_mlp", "decentralized_mlp", "gnn_policy"})
_SMOKE_ONLY_REPRESENTATIONS = frozenset({"smoke_template", "action_scale_probe"})
_SMOKE_IMPLEMENTATION_MECHANISMS = frozenset({"smoke_template", "action_scale_probe"})
_NEURAL_IMPLEMENTATION_MECHANISMS = frozenset(
    {"opencode_candidate", "trainable_module", "trained_checkpoint"}
)


def _default_candidate_visible_splits() -> list[CandidateVisibleSplit]:
    return ["search", "validation"]


def _default_candidate_implementation_mechanisms() -> list[CandidateImplementationMechanism]:
    return ["manual_candidate", "builtin_policy"]


def _default_candidate_action_formats() -> list[CandidateActionFormat]:
    return ["simulator_action"]


def _action_shape_num_actions(value: str) -> int | None:
    match = _ACTION_SHAPE_RE.match(value)
    if match is None:
        return None
    token = match.group("action_dim")
    if token == "|F|":
        return None
    return int(token)


class DiscoveryTargetConfig(BaseModel):
    """Target simulator scenario and metric for candidate evaluation."""

    model_config = ConfigDict(extra="forbid")

    scenario: str
    experiment: Path
    primary_metric: Literal["mean_total_cost"] = "mean_total_cost"

    @field_validator("scenario")
    @classmethod
    def scenario_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("scenario must not be empty")
        return value

    @field_validator("experiment")
    @classmethod
    def experiment_path_must_exist(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"target.experiment does not exist: {value}")
        return value


class DiscoveryCandidateConfig(BaseModel):
    """Candidate interface, import, and mutation boundaries."""

    model_config = ConfigDict(extra="forbid")

    family: CandidateFamily
    representations: list[str] = Field(default_factory=list)
    policy_search_representations: list[str] = Field(default_factory=list)
    implementation_mechanisms: list[CandidateImplementationMechanism] = Field(
        default_factory=_default_candidate_implementation_mechanisms
    )
    action_formats: list[CandidateActionFormat] = Field(
        default_factory=_default_candidate_action_formats
    )
    action_shape: str
    allowed_imports: list[str]
    mutation_scope: list[str]

    @field_validator(
        "representations",
        "allowed_imports",
        "mutation_scope",
        "implementation_mechanisms",
        "action_formats",
    )
    @classmethod
    def non_empty_list(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("representations")
    @classmethod
    def representation_names_must_be_explicit(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value]
        if any(not item for item in normalized):
            raise ValueError("representation entries must not be empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("representation entries must be unique")
        return normalized

    @field_validator("action_shape")
    @classmethod
    def action_shape_must_be_flat_batched(cls, value: str) -> str:
        if _ACTION_SHAPE_RE.match(value) is None:
            raise ValueError(
                "action_shape must use flat batched format, for example '(B, 375)' or '(B, |F|)'"
            )
        return value

    @field_validator("allowed_imports")
    @classmethod
    def imports_must_be_explicit(cls, value: list[str]) -> list[str]:
        forbidden = {"socket", "subprocess", "requests", "urllib", "multiprocessing"}
        normalized = [module.strip() for module in value]
        if any(not module for module in normalized):
            raise ValueError("allowed_imports entries must not be empty")
        top_level = {module.split(".", 1)[0] for module in normalized}
        found = sorted(forbidden.intersection(top_level))
        if found:
            raise ValueError(f"forbidden candidate import(s): {found}")
        return normalized

    @field_validator("implementation_mechanisms", "action_formats")
    @classmethod
    def list_entries_must_be_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("candidate contract list entries must be unique")
        return value

    @model_validator(mode="after")
    def representation_contract_is_consistent(self) -> DiscoveryCandidateConfig:
        if not self.policy_search_representations:
            self.policy_search_representations = list(self.representations)
        else:
            normalized = [item.strip() for item in self.policy_search_representations]
            if any(not item for item in normalized):
                raise ValueError("policy_search_representations entries must not be empty")
            if len(set(normalized)) != len(normalized):
                raise ValueError("policy_search_representations entries must be unique")
            self.policy_search_representations = normalized
        smoke_representations = set(self.representations).intersection(_SMOKE_ONLY_REPRESENTATIONS)
        neural_representations = (
            set(self.representations).union(self.policy_search_representations)
        ).intersection(_NEURAL_POLICY_REPRESENTATIONS)
        smoke_mechanisms = set(self.implementation_mechanisms).intersection(
            _SMOKE_IMPLEMENTATION_MECHANISMS
        )
        neural_mechanisms = set(self.implementation_mechanisms).intersection(
            _NEURAL_IMPLEMENTATION_MECHANISMS
        )
        if smoke_representations and not smoke_mechanisms:
            raise ValueError(
                "smoke-only representations require an explicit smoke implementation "
                f"mechanism, got representations={sorted(smoke_representations)}"
            )
        if smoke_mechanisms and not smoke_representations:
            raise ValueError(
                "smoke implementation mechanisms require an explicit smoke-only "
                "representation such as 'smoke_template' or 'action_scale_probe'"
            )
        if neural_representations and not neural_mechanisms:
            raise ValueError(
                "centralized_mlp, decentralized_mlp, and gnn_policy require an "
                "implementation mechanism such as trainable_module, trained_checkpoint, "
                "or opencode_candidate"
            )
        if neural_representations and smoke_mechanisms and not neural_mechanisms:
            raise ValueError(
                "centralized_mlp, decentralized_mlp, and gnn_policy cannot be backed "
                "only by smoke implementation mechanisms"
            )
        if neural_representations and "raw_representation" not in self.action_formats:
            raise ValueError(
                "centralized_mlp, decentralized_mlp, and gnn_policy require "
                "raw_representation so evaluator-owned action decoding is explicit"
            )
        if smoke_representations and "raw_representation" not in self.action_formats:
            raise ValueError(
                "smoke/action-scale probe representations must allow raw_representation "
                "so evaluator-owned decoding is explicit"
            )
        return self


class DiscoverySeedBundleConfig(BaseModel):
    """Seed split metadata loaded from configs/discovery/seeds/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    name: str
    split: SeedSplit
    candidate_visible: bool
    common_random_numbers: bool
    deterministic_stream_replay: bool
    seed_ids: list[int]
    num_envs: int
    episode_horizon: int
    notes: Any | None = None

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name must not be empty")
        return value

    @field_validator("seed_ids")
    @classmethod
    def seed_ids_non_empty_unique(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("seed_ids must not be empty")
        if len(set(value)) != len(value):
            raise ValueError("seed_ids must be unique")
        return value

    @field_validator("num_envs", "episode_horizon")
    @classmethod
    def rollout_budget_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"seed-bundle rollout budget must be positive, got {value}")
        return value

    @model_validator(mode="after")
    def visibility_matches_split(self) -> DiscoverySeedBundleConfig:
        if self.split == "promotion" and self.candidate_visible:
            raise ValueError("promotion seed bundle must not be candidate-visible")
        if self.split in {"search", "validation"} and not self.candidate_visible:
            raise ValueError(f"{self.split} seed bundle must be candidate-visible")
        return self


def _load_seed_bundle(path: Path) -> DiscoverySeedBundleConfig:
    if not path.exists():
        raise ValueError(f"seed bundle path does not exist: {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"seed bundle must be a YAML mapping: {path}")
    return DiscoverySeedBundleConfig(**raw)


class DiscoverySeedsConfig(BaseModel):
    """Named seed bundles for search, validation, and hidden promotion."""

    model_config = ConfigDict(extra="forbid")

    search: Path
    validation: Path
    promotion: Path
    common_random_numbers: bool = True
    candidate_visible_splits: list[CandidateVisibleSplit] = Field(
        default_factory=_default_candidate_visible_splits
    )

    @field_validator("search", "validation", "promotion")
    @classmethod
    def seed_path_must_exist(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"seed bundle path does not exist: {value}")
        return value

    @field_validator("candidate_visible_splits")
    @classmethod
    def candidate_visible_splits_unique(
        cls, value: list[CandidateVisibleSplit]
    ) -> list[CandidateVisibleSplit]:
        if len(set(value)) != len(value):
            raise ValueError("candidate_visible_splits must be unique")
        return value

    @model_validator(mode="after")
    def seed_bundles_match_declared_splits(self) -> DiscoverySeedsConfig:
        bundles = {
            "search": _load_seed_bundle(self.search),
            "validation": _load_seed_bundle(self.validation),
            "promotion": _load_seed_bundle(self.promotion),
        }
        for expected_split, bundle in bundles.items():
            if bundle.split != expected_split:
                raise ValueError(f"{expected_split} seed bundle declares split={bundle.split!r}")
            if self.common_random_numbers and not bundle.common_random_numbers:
                raise ValueError(f"{expected_split} seed bundle disables common_random_numbers")
        visible = {split for split, bundle in bundles.items() if bundle.candidate_visible}
        if visible != set(self.candidate_visible_splits):
            raise ValueError(
                "candidate_visible_splits must match seed bundle visibility "
                f"(expected {sorted(visible)}, got {sorted(self.candidate_visible_splits)})"
            )
        return self


class DiscoveryGateBudgetConfig(BaseModel):
    """Per-gate runtime, memory, device, and rollout budget.

    Device selection is normally inherited from the experiment-level compute
    config via ``device_source: experiment_compute``. A gate may pin a literal
    device (e.g. ``device: cpu`` on ``static_scan``) as an explicit opt-out.
    Exactly one of ``device`` or ``device_source`` must be set.
    """

    model_config = ConfigDict(extra="forbid")

    timeout_sec: int
    memory_bytes: int = Field(
        description=(
            "Positive values are hard peak-memory caps; non-positive values "
            "disable memory-cap enforcement for this gate."
        )
    )
    device: str | None = None
    device_source: Literal["experiment_compute"] | None = None
    num_envs: int | None = None
    episode_horizon: int | None = None
    target_wall_clock_sec: float | None = None
    act_timing_warmup: int = 3
    act_timing_repeats: int = 10
    max_act_time_ratio: float | None = None
    runtime_sync_policy: RuntimeSyncPolicy = "cpu_diagnostic"

    @field_validator("timeout_sec")
    @classmethod
    def timeout_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"timeout_sec must be positive, got {value}")
        return value

    @field_validator("device")
    @classmethod
    def device_is_recognized(cls, value: str | None) -> str | None:
        if value is None:
            return value
        device = value.strip()
        if device == "cpu" or device == "cuda" or re.fullmatch(r"cuda:\d+", device):
            return device
        raise ValueError(f"device must be 'cpu', 'cuda', or 'cuda:<idx>', got {value!r}")

    @field_validator("num_envs", "episode_horizon")
    @classmethod
    def positive_optional_int(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError(f"budget value must be positive when set, got {value}")
        return value

    @field_validator("target_wall_clock_sec")
    @classmethod
    def wall_clock_positive(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError(f"target_wall_clock_sec must be positive, got {value}")
        return value

    @field_validator("act_timing_warmup", "act_timing_repeats")
    @classmethod
    def timing_iterations_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"timing iteration count must be positive, got {value}")
        return value

    @field_validator("max_act_time_ratio")
    @classmethod
    def act_ratio_positive(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError(f"max_act_time_ratio must be positive, got {value}")
        return value

    @model_validator(mode="after")
    def exactly_one_device_source(self) -> DiscoveryGateBudgetConfig:
        """Exactly one of ``device`` or ``device_source`` must be set."""
        if self.device is None and self.device_source is None:
            raise ValueError(
                "gate budget requires exactly one of 'device' (literal like "
                "'cpu' or 'cuda:0') or 'device_source' (e.g. "
                "'experiment_compute' to inherit from configs/runtime/compute.yaml)."
            )
        if self.device is not None and self.device_source is not None:
            raise ValueError(
                "gate budget must not set both 'device' and 'device_source'. "
                "Use 'device_source: experiment_compute' by default and pin a "
                "literal 'device' only when the gate intentionally overrides."
            )
        return self


class DiscoveryGateConfig(BaseModel):
    """One evaluator gate in the discovery cascade."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: DiscoveryGateKind | None = None
    seed_split: SeedSplit
    budget: DiscoveryGateBudgetConfig
    target: DiscoveryTargetConfig | None = None


class DiscoveryContextBudgetConfig(BaseModel):
    """Bounded LLM/NAT working-context budget for one context section.

    The fields are explicit units used by later context-pack builders. They
    bound prompt-facing summaries only and do not change evaluator, simulator,
    rollout, seed, reward, cost, KPI, or ranking semantics.
    """

    model_config = ConfigDict(extra="forbid")

    max_items: int = 24
    max_chars_per_item: int = 1200
    max_total_chars: int = 12000
    max_bytes: int | None = None

    @field_validator("max_items", "max_chars_per_item", "max_total_chars")
    @classmethod
    def positive_required_budget(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"context budget values must be positive, got {value}")
        return value

    @field_validator("max_bytes")
    @classmethod
    def positive_optional_bytes(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError(f"max_bytes must be positive when set, got {value}")
        return value


class DiscoveryScoringConfig(BaseModel):
    """Scoring policy for evaluator-owned artifacts.

    The primary metric remains simulator-owned ``mean_total_cost``. Pareto and
    user-preference fields are selector/reporting hooks around evaluator
    evidence; they do not redefine transition, cost, reward, KPI, or final
    promotion semantics.
    """

    model_config = ConfigDict(extra="forbid")

    primary_metric: Literal["mean_total_cost"] = "mean_total_cost"
    pareto_metrics: list[str] = Field(default_factory=_default_pareto_metrics)
    lower_is_better: list[str] = Field(default_factory=_default_lower_is_better_metrics)
    higher_is_better: list[str] = Field(default_factory=_default_higher_is_better_metrics)
    user_preference_weights: dict[str, float] = Field(default_factory=dict)
    max_percent_delta_for_escalation: float = 0.0

    @field_validator("pareto_metrics", "lower_is_better", "higher_is_better")
    @classmethod
    def metric_lists_must_be_non_empty_unique(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("scoring metric lists must not be empty")
        normalized = [item.strip() for item in value]
        if any(not item for item in normalized):
            raise ValueError("scoring metric names must not be empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("scoring metric lists must not contain duplicates")
        return normalized

    @field_validator("user_preference_weights")
    @classmethod
    def user_preference_weights_must_be_finite(cls, value: dict[str, float]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for key, weight in value.items():
            metric = key.strip()
            if not metric:
                raise ValueError("user preference metric names must not be empty")
            if weight != weight or weight in {float("inf"), float("-inf")}:
                raise ValueError(f"user preference weight for {metric!r} must be finite")
            normalized[metric] = float(weight)
        return normalized


class DiscoveryTrainableStageConfig(BaseModel):
    """Training evidence tier for checkpoint-backed discovery candidates.

    These fields classify training evidence and checkpoint selection only. They
    do not alter simulator transition, reward, cost, KPI, rollout, graph, or
    seed semantics.
    """

    model_config = ConfigDict(extra="forbid")

    evidence_tier: TrainableEvidenceTier
    purpose: str
    gate_name: str
    ranking_eligible: bool
    candidate_context_role: str
    max_wall_clock_sec: float | None = None
    min_total_steps: int = 1
    checkpoint_selection_metric: Literal["latest_env_steps", "min_eval_mean_cost"] = (
        "latest_env_steps"
    )

    @field_validator("purpose", "gate_name", "candidate_context_role")
    @classmethod
    def text_fields_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("trainable stage text fields must not be empty")
        return value

    @field_validator("max_wall_clock_sec")
    @classmethod
    def max_wall_clock_positive(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("max_wall_clock_sec must be positive when set")
        return value

    @field_validator("min_total_steps")
    @classmethod
    def min_total_steps_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("min_total_steps must be positive")
        return value

    @model_validator(mode="after")
    def ranking_flag_matches_tier(self) -> DiscoveryTrainableStageConfig:
        if self.evidence_tier == "smoke" and self.ranking_eligible:
            raise ValueError("smoke trainable stages cannot be ranking_eligible")
        if self.evidence_tier in {"ranking", "promotion"} and not self.ranking_eligible:
            raise ValueError("ranking and promotion trainable stages must be ranking_eligible")
        return self


class DiscoveryTrainableConfig(BaseModel):
    """Trainable-candidate stage configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    default_stage: str = "trainable_smoke"
    stages: dict[str, DiscoveryTrainableStageConfig] = Field(default_factory=dict)

    @field_validator("default_stage")
    @classmethod
    def default_stage_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("trainable.default_stage must not be empty")
        return value

    @model_validator(mode="after")
    def default_stage_exists_when_enabled(self) -> DiscoveryTrainableConfig:
        if self.enabled:
            if not self.stages:
                raise ValueError("trainable.enabled requires at least one stage")
            if self.default_stage not in self.stages:
                raise ValueError(
                    "trainable.default_stage must name a configured stage when enabled"
                )
        return self


class DiscoveryBaselineEvidenceConfig(BaseModel):
    """Baseline evidence role metadata for planning and review context.

    These fields classify a baseline evidence pack. They do not redefine
    simulator, rollout, seed, score, baseline, KPI, or promotion semantics.
    """

    model_config = ConfigDict(extra="forbid")

    evidence_tier: BaselineEvidenceTier
    purpose: str
    gate_name: str
    ranking_eligible: bool
    candidate_context_role: str

    @field_validator("purpose", "gate_name", "candidate_context_role")
    @classmethod
    def text_fields_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("baseline evidence text fields must not be empty")
        return value

    @model_validator(mode="after")
    def ranking_flag_matches_tier(self) -> DiscoveryBaselineEvidenceConfig:
        if self.evidence_tier == "smoke" and self.ranking_eligible:
            raise ValueError("smoke baseline evidence cannot be ranking_eligible")
        if self.evidence_tier in {"ranking", "promotion"} and not self.ranking_eligible:
            raise ValueError("ranking and promotion baseline evidence must be ranking_eligible")
        if self.gate_name == "baseline_smoke" and (
            self.ranking_eligible
            or self.candidate_context_role != "non_ranking_smoke_wiring_evidence"
        ):
            raise ValueError("baseline_smoke must remain non-ranking smoke wiring evidence")
        return self


class DiscoveryCascadeConfig(BaseModel):
    """Progressive gate escalation settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    stop_on_failed_gate: bool = True
    require_non_worse_for_expensive_gates: bool = True
    expensive_gate_kinds: list[DiscoveryGateKind] = Field(
        default_factory=_default_expensive_gate_kinds
    )

    @field_validator("expensive_gate_kinds")
    @classmethod
    def expensive_gate_kinds_unique(cls, value: list[DiscoveryGateKind]) -> list[DiscoveryGateKind]:
        if len(set(value)) != len(value):
            raise ValueError("cascade.expensive_gate_kinds must be unique")
        return value


class DiscoveryAutomationConfig(BaseModel):
    """Unattended discovery run controls.

    These fields bound offline orchestration only. They do not grant promotion
    authority or redefine simulator, evaluator, rollout, seed, reward, cost,
    KPI, or ranking semantics.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    automation_level: AutomationLevel = "manual"
    candidate_budget: int = 100
    wall_clock_budget_sec: float | None = None
    gpu_hour_budget: float | None = None
    batch_size: int = 1
    planning_interval: int = 1
    max_failure_rate: float | None = None
    max_repeated_failures: int | None = None
    max_no_improvement_batches: int | None = None
    allow_hidden_promotion_gates: bool = False
    allow_pr_creation: bool = False
    allow_champion_status: bool = False
    allow_human_decision_synthesis: bool = False

    @field_validator("candidate_budget", "batch_size", "planning_interval")
    @classmethod
    def positive_int_controls(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"automation integer controls must be positive, got {value}")
        return value

    @field_validator("wall_clock_budget_sec", "gpu_hour_budget")
    @classmethod
    def positive_optional_float(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError(f"automation budget must be positive when set, got {value}")
        return value

    @field_validator("max_failure_rate")
    @classmethod
    def failure_rate_in_unit_interval(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("max_failure_rate must be between 0 and 1 inclusive")
        return value

    @field_validator("max_repeated_failures", "max_no_improvement_batches")
    @classmethod
    def positive_optional_stop_count(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError(f"automation stop counts must be positive when set, got {value}")
        return value

    @model_validator(mode="after")
    def promotion_permissions_fail_closed(self) -> DiscoveryAutomationConfig:
        enabled_permissions = [
            field for field in _PROMOTION_PERMISSION_FIELDS if bool(getattr(self, field))
        ]
        if enabled_permissions:
            raise ValueError(
                "automation promotion permissions must stay false in Discovery Mode: "
                f"{enabled_permissions}"
            )
        return self


class DiscoveryWorkflowConfig(BaseModel):
    """Artifact-counting contract for the bounded discovery workflow.

    The count is workflow metadata only. It does not redefine simulator,
    evaluator, rollout, seed, reward, cost, KPI, graph, or promotion semantics.
    """

    model_config = ConfigDict(extra="forbid")

    target_nn_candidates: Literal[10] = 10


def _validate_agent_orchestration_permissions(
    value: list[str],
    *,
    field_label: str,
    forbidden_label: str,
) -> list[str]:
    if not value:
        raise ValueError(f"{field_label} must not be empty")
    normalized = [permission.strip() for permission in value]
    if any(not permission for permission in normalized):
        raise ValueError(f"{field_label} entries must not be empty")
    forbidden = {
        "change_simulator",
        "change_reward",
        "change_cost",
        "change_kpi",
        "read_hidden_promotion_seeds",
    }
    found = sorted(forbidden.intersection(normalized))
    if found:
        raise ValueError(f"forbidden {forbidden_label} permission(s): {found}")
    return normalized


class AgentWorkflowConfig(BaseModel):
    """Runtime-neutral workflow inputs for discovery agent orchestration.

    In Phase 1 this remains a compatibility surface over legacy NAT workflow
    YAML. It selects orchestration inputs only and does not define simulator,
    evaluator, rollout, seed, reward, cost, KPI, or ranking semantics.
    """

    model_config = ConfigDict(extra="forbid")

    workflow_config: Path | None = None
    trace_dir: Path = Path("nat/traces")

    @field_validator("workflow_config")
    @classmethod
    def workflow_config_must_be_safe_when_present(cls, value: Path | None) -> Path | None:
        if value is None:
            return value
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("agent_runtime.workflow.workflow_config must be relative")
        if not value.exists():
            raise ValueError(f"agent_runtime.workflow.workflow_config does not exist: {value}")
        return value

    @field_validator("trace_dir")
    @classmethod
    def trace_dir_must_be_relative(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("agent_runtime.workflow.trace_dir must be relative")
        return value


class AgentRuntimeConfig(BaseModel):
    """Runtime-neutral discovery agent runtime selection.

    The only supported Phase 1 runtime is ``nat_legacy``. This model is a
    temporary compatibility layer, not Deep Agents migration completion.
    """

    model_config = ConfigDict(extra="forbid")

    runtime: AgentRuntimeName = "nat_legacy"
    workflow: AgentWorkflowConfig = Field(default_factory=AgentWorkflowConfig)
    permissions: list[str] = Field(default_factory=lambda: ["read_artifacts", "write_trace"])
    legacy_compatibility_adapter: Literal["nat"] = "nat"

    @field_validator("permissions")
    @classmethod
    def permissions_non_empty_explicit(cls, value: list[str]) -> list[str]:
        return _validate_agent_orchestration_permissions(
            value,
            field_label="agent_runtime.permissions",
            forbidden_label="agent runtime",
        )

    @classmethod
    def from_nat_config(cls, nat: DiscoveryNatConfig) -> AgentRuntimeConfig:
        return cls(
            runtime="nat_legacy",
            workflow=AgentWorkflowConfig(
                workflow_config=nat.workflow_config,
                trace_dir=nat.trace_dir,
            ),
            permissions=list(nat.permissions),
            legacy_compatibility_adapter="nat",
        )


class DiscoveryNatConfig(BaseModel):
    """NAT orchestration settings for discovery agent commands.

    Legacy compatibility settings for the NAT-backed Phase 1 agent runtime
    adapter. This config only selects offline orchestration inputs. It does not
    define simulator, evaluator, rollout, seed, reward, cost, KPI, or ranking
    semantics.
    """

    model_config = ConfigDict(extra="forbid")

    workflow_config: Path | None = None
    trace_dir: Path = Path("nat/traces")
    permissions: list[str] = Field(default_factory=lambda: ["read_artifacts", "write_trace"])

    @field_validator("permissions")
    @classmethod
    def permissions_non_empty_explicit(cls, value: list[str]) -> list[str]:
        return _validate_agent_orchestration_permissions(
            value,
            field_label="nat.permissions",
            forbidden_label="NAT",
        )

    @field_validator("workflow_config")
    @classmethod
    def workflow_config_must_be_safe_when_present(cls, value: Path | None) -> Path | None:
        if value is None:
            return value
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("nat.workflow_config must be a relative path without traversal")
        if not value.exists():
            raise ValueError(f"nat.workflow_config does not exist: {value}")
        return value

    @field_validator("trace_dir")
    @classmethod
    def trace_dir_must_be_relative(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("nat.trace_dir must be a relative path without traversal")
        return value


class DiscoveryTs1ReadinessConfig(BaseModel):
    """Claim-gate metadata for TS1 representation-ranking evidence.

    This checklist records whether TS1 evidence can support representation
    ranking claims. It is reporting/promotion metadata only and does not change
    simulator, rollout, baseline, graph, demand, lead-time, cost, reward, or KPI
    semantics.
    """

    model_config = ConfigDict(extra="forbid")

    claim_mode: Ts1ClaimMode = "representation_ranking"
    baseline_calibration_status: str = (
        "human_accepted: the current TS1 (s, S) baseline calibration is accepted "
        "for representation-ranking discovery claims"
    )
    baseline_calibration_ready: bool = True
    observation_feature_status: str = (
        "pipeline observation aggregates inbound quantity per node/SKU across "
        "lead-time bucket and inbound edge; this candidate-visible observation "
        "policy is human accepted for TS1 representation-ranking claims"
    )
    observation_feature_ready: bool = True
    candidate_visible_state_policy: str = (
        "candidate sees evaluator observation schema only; simulator state, "
        "transitions, and promotion seeds remain evaluator-owned"
    )
    candidate_visible_state_ready: bool = True
    validation_tests: list[str] = Field(
        default_factory=lambda: [
            "uv run python -m pytest tests/performance/test_ts1_structure.py -q"
        ]
    )
    validation_tests_passed: bool = True
    limitation_label: str = "human_accepted_ts1_readiness"
    require_gpu_runtime_probe_for_promotion: bool = True

    @field_validator(
        "baseline_calibration_status",
        "observation_feature_status",
        "candidate_visible_state_policy",
        "limitation_label",
    )
    @classmethod
    def text_fields_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("TS1 readiness text fields must not be empty")
        return value

    @field_validator("validation_tests")
    @classmethod
    def validation_tests_non_empty(cls, value: list[str]) -> list[str]:
        if not value or any(not item.strip() for item in value):
            raise ValueError("TS1 readiness validation_tests must not be empty")
        return value

    @model_validator(mode="after")
    def representation_ranking_requires_ready_checklist(
        self,
    ) -> DiscoveryTs1ReadinessConfig:
        if self.claim_mode == "representation_ranking" and not (
            self.baseline_calibration_ready
            and self.observation_feature_ready
            and self.candidate_visible_state_ready
            and self.validation_tests_passed
        ):
            raise ValueError(
                "TS1 representation_ranking claim mode requires baseline calibration, "
                "observation features, candidate-visible state policy, and validation "
                "tests to be ready"
            )
        return self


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
    cascade: DiscoveryCascadeConfig = Field(default_factory=DiscoveryCascadeConfig)
    scoring: DiscoveryScoringConfig = Field(default_factory=DiscoveryScoringConfig)
    baseline_evidence: dict[str, DiscoveryBaselineEvidenceConfig] = Field(default_factory=dict)
    trainable: DiscoveryTrainableConfig = Field(default_factory=DiscoveryTrainableConfig)
    automation: DiscoveryAutomationConfig = Field(default_factory=DiscoveryAutomationConfig)
    workflow: DiscoveryWorkflowConfig = Field(default_factory=DiscoveryWorkflowConfig)
    context_budgets: dict[str, DiscoveryContextBudgetConfig] = Field(
        default_factory=_default_context_budgets
    )
    agent_runtime: AgentRuntimeConfig | None = None
    nat: DiscoveryNatConfig | None = None
    ts1_readiness: DiscoveryTs1ReadinessConfig = Field(default_factory=DiscoveryTs1ReadinessConfig)
    notes: Any | None = None

    @field_validator("gates")
    @classmethod
    def gates_not_empty(cls, value: list[DiscoveryGateConfig]) -> list[DiscoveryGateConfig]:
        if not value:
            raise ValueError("gates must not be empty")
        names = [gate.name for gate in value]
        if len(set(names)) != len(names):
            raise ValueError("gate names must be unique")
        return value

    @field_validator("context_budgets")
    @classmethod
    def context_budgets_have_named_sections(
        cls, value: dict[str, DiscoveryContextBudgetConfig]
    ) -> dict[str, DiscoveryContextBudgetConfig]:
        if not value:
            raise ValueError("context_budgets must not be empty")
        normalized: dict[str, DiscoveryContextBudgetConfig] = {}
        for section, budget in value.items():
            name = section.strip()
            if not name:
                raise ValueError("context_budgets section names must not be empty")
            normalized[name] = budget
        return normalized

    @model_validator(mode="after")
    def cross_field_discovery_contract(self) -> DiscoveryConfig:
        if not self.trusted_external_artifact_store:
            if self.artifact_root.is_absolute() or ".." in self.artifact_root.parts:
                raise ValueError(
                    "artifact_root must be a relative path under artifacts/discovery/ "
                    "unless trusted_external_artifact_store is true"
                )
            root = self.artifact_root.as_posix().rstrip("/")
            if root != "artifacts/discovery" and not root.startswith("artifacts/discovery/"):
                raise ValueError(
                    "artifact_root must stay under artifacts/discovery/ unless "
                    "trusted_external_artifact_store is true"
                )
        if self.agent_runtime is None and self.nat is not None:
            self.agent_runtime = AgentRuntimeConfig.from_nat_config(self.nat)
        if self.agent_runtime is not None and self.nat is not None:
            expected = AgentRuntimeConfig.from_nat_config(self.nat)
            if self.agent_runtime.runtime != "nat_legacy":
                raise ValueError("agent_runtime.runtime must be nat_legacy in Phase 1")
            if self.agent_runtime.workflow != expected.workflow:
                raise ValueError(
                    "agent_runtime.workflow must match nat workflow settings during "
                    "legacy NAT compatibility"
                )
            if self.agent_runtime.permissions != expected.permissions:
                raise ValueError(
                    "agent_runtime.permissions must match nat.permissions during "
                    "legacy NAT compatibility"
                )
            if self.agent_runtime.legacy_compatibility_adapter != "nat":
                raise ValueError("agent_runtime.legacy_compatibility_adapter must be nat")

        actual_dim = _action_shape_num_actions(self.candidate.action_shape)
        expected_dim = _KNOWN_ACTION_DIMS.get(self.target.scenario)
        if actual_dim is None:
            raise ValueError(
                "candidate.action_shape must use a concrete action dimension in "
                "DiscoveryConfig; resolve '(B, |F|)' from the target scenario"
            )
        if expected_dim is not None and actual_dim != expected_dim:
            raise ValueError(
                f"candidate.action_shape {self.candidate.action_shape!r} does not match "
                f"scenario {self.target.scenario!r} action dimension {expected_dim}"
            )
        for gate in self.gates:
            kind = _gate_kind(gate)
            if (
                kind in {"held_out_promotion", "champion_bakeoff"}
                and gate.seed_split != "promotion"
            ):
                raise ValueError(f"{kind} gates must use the hidden promotion seed split")
            if kind in {"ts1_search_ranking", "ts2_scaled_ranking"} and gate.seed_split != "search":
                raise ValueError(f"{kind} gates must use the search seed split")
            if kind == "ts1_validation_ranking" and gate.seed_split != "validation":
                raise ValueError("ts1_validation_ranking gates must use the validation seed split")
            if (
                kind == "ts2_scaled_ranking"
                and self.target.scenario != "test_structure_2"
                and (gate.target is None or gate.target.scenario != "test_structure_2")
            ):
                raise ValueError(
                    "ts2_scaled_ranking gates on non-TS2 discovery configs must declare "
                    "target.scenario='test_structure_2'"
                )
        if self.baseline_evidence:
            gates_by_name = {gate.name: gate for gate in self.gates}
            for key, evidence in self.baseline_evidence.items():
                if key != evidence.gate_name:
                    raise ValueError("baseline_evidence entries must be keyed by their gate_name")
                gate = gates_by_name.get(evidence.gate_name)
                if gate is None:
                    raise ValueError(f"baseline_evidence.{key} does not match a configured gate")
                kind = _gate_kind(gate)
                if (
                    kind
                    in {
                        "static_scan",
                        "toy_invariant_rollout",
                        "baseline_smoke",
                        "runtime_gpu_hot_path",
                    }
                    and evidence.ranking_eligible
                ):
                    raise ValueError(
                        f"baseline_evidence.{key} is a non-ranking gate and cannot "
                        "be ranking_eligible"
                    )
                if kind == "ts1_search_ranking" and not evidence.ranking_eligible:
                    raise ValueError(
                        "baseline_evidence.ts1_search_ranking must be ranking_eligible"
                    )
                if kind in {"held_out_promotion", "champion_bakeoff"} and (
                    "hidden" not in evidence.candidate_context_role
                ):
                    raise ValueError(f"baseline_evidence.{key} must label hidden promotion context")
        scoring_metric_sets = [
            set(self.scoring.lower_is_better),
            set(self.scoring.higher_is_better),
        ]
        overlap = sorted(scoring_metric_sets[0].intersection(scoring_metric_sets[1]))
        if overlap:
            raise ValueError(
                f"scoring metrics cannot be both lower and higher is better: {overlap}"
            )
        return self


def _gate_kind(gate: DiscoveryGateConfig) -> str:
    return gate.kind or gate.name


__all__ = [
    "AgentRuntimeConfig",
    "AgentRuntimeName",
    "AgentWorkflowConfig",
    "AutomationLevel",
    "BaselineEvidenceTier",
    "CandidateActionFormat",
    "CandidateFamily",
    "CandidateImplementationMechanism",
    "CandidateVisibleSplit",
    "DiscoveryAutomationConfig",
    "DiscoveryBaselineEvidenceConfig",
    "DiscoveryCandidateConfig",
    "DiscoveryCascadeConfig",
    "DiscoveryConfig",
    "DiscoveryContextBudgetConfig",
    "DiscoveryGateBudgetConfig",
    "DiscoveryGateConfig",
    "DiscoveryGateKind",
    "DiscoveryNatConfig",
    "DiscoveryScoringConfig",
    "DiscoverySeedBundleConfig",
    "DiscoverySeedsConfig",
    "DiscoveryTargetConfig",
    "DiscoveryTrainableConfig",
    "DiscoveryTrainableStageConfig",
    "DiscoveryTs1ReadinessConfig",
    "DiscoveryWorkflowConfig",
    "RuntimeSyncPolicy",
    "SeedSplit",
    "TrainableEvidenceTier",
    "Ts1ClaimMode",
]
