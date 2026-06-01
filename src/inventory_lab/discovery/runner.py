"""Discovery runner orchestration.

The runner owns offline orchestration artifacts only. It delegates simulator
construction, rollout, scoring, baselines, seed handling, and evaluator artifact
writing to :mod:`inventory_lab.discovery.evaluator`.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import multiprocessing as mp
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from pydantic import BaseModel, ConfigDict, Field

from inventory_lab.config.discovery import (
    DiscoveryAutomationConfig,
    DiscoveryConfig,
    DiscoveryGateConfig,
    GateExecutionMode,
)

from .agent_runtime import AgentWorkflowExecutorProtocol
from .artifacts import normalize_artifact_path_for_storage
from .combination import (
    IdeaCombinationPlan,
    load_latest_combination_plan,
)
from .constants import (
    TS2_PASS_THROUGH_ACTION_SHAPE,
    TS2_PASS_THROUGH_GATE_KIND,
    TS2_PASS_THROUGH_GATE_NAME,
    TS2_PASS_THROUGH_MANIFEST_PATH,
    TS2_PASS_THROUGH_OUTPUT_DIR,
    TS2_PASS_THROUGH_RESOLUTION_PATH,
    TS2_PASS_THROUGH_RESULT_PATH,
    TS2_PASS_THROUGH_SCENARIO,
    ts2_pass_through_candidate_result_relative_path,
    ts2_pass_through_manifest_relative_path,
)
from .evaluator import (
    DiscoveryEvaluateResult,
    load_discovery_config,
    load_seed_bundle,
    run_discover_evaluate,
)
from .experiment_tree import (
    ExperimentNodeStatus,
    ExperimentTreeNode,
    ExperimentTreeStore,
    _budget_from_gate,
    _stopping_criteria,
    build_experiment_tree_from_runner,
    review_experiment_tree,
    write_automated_review_report,
)
from .ideas import IdeaCatalog
from .models import (
    CandidateBudgets,
    CandidateHashes,
    CandidateLineage,
    CandidateRecord,
    ContractDiagnostic,
    DiscoveryScore,
    IdeaRecord,
    SelectorDecision,
    TS2PassThroughArtifactRef,
    TS2PassThroughCandidateResult,
    TS2PassThroughExclusionReason,
    TS2PassThroughManifest,
    TS2PassThroughResolvedCandidate,
    contract_diagnostic,
)
from .prompts import candidate_execution_budget, candidate_preflight_budget
from .representations import SMOKE_ONLY_REPRESENTATIONS
from .reproducibility import (
    build_gate_catalog,
    gate_action_shape,
    gate_kind,
    gate_target,
    seed_split_summaries,
)
from .reproducibility import (
    stable_hash as stable_repro_hash,
)
from .seed_visibility import find_seed_id_leaks
from .selector import load_latest_selector_decision, resolve_ts2_pass_through_candidates
from .static_scan import scan_candidate_file
from .task_packets import TaskPacketArtifactBundle

RunnerNodeStatus = Literal["generated", "passed", "failed"]
RunnerSourceKind = Literal[
    "builtin",
    "template",
    "mutation",
    "agent_candidate",
    "trainable",
]


class RunnerNode(BaseModel):
    """One candidate node retained by the discovery candidate store."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    sequence: int
    generation: int
    candidate_ref: str
    discovery_config_path: str | None = None
    source_kind: RunnerSourceKind
    family: str
    representation: str
    policy_search_representation: str
    action_format: str = "simulator_action"
    implementation_mechanism: str = "manual_candidate"
    mutation_kind: str
    parent_ids: list[str] = Field(default_factory=list)
    diversity_key: str
    hypothesis: str
    status: RunnerNodeStatus = "generated"
    primary_metric: float | None = None
    failure_category: str | None = None
    failure_reason: str | None = None
    evaluator_candidate_id: str | None = None
    score_path: str | None = None
    candidate_record_path: str | None = None
    run_dir: str | None = None
    prompt_summary: str | None = None
    runtime_sec: float | None = None
    peak_memory_bytes: int | None = None
    expected_device: str | None = None
    idea_ids: list[str] = Field(default_factory=list)
    selector_decision_id: str | None = None
    combination_plan_id: str | None = None
    ablation_arm_id: str | None = None

    @property
    def evaluated(self) -> bool:
        return self.status in {"passed", "failed"}


@dataclass(frozen=True)
class CandidatePlan:
    """A candidate ready to enter the evaluator."""

    node_id: str
    sequence: int
    generation: int
    candidate_ref: str
    source_kind: RunnerSourceKind
    family: str
    representation: str
    policy_search_representation: str
    action_format: str
    implementation_mechanism: str
    mutation_kind: str
    parent_ids: list[str]
    diversity_key: str
    hypothesis: str
    discovery_config_path: str | None = None
    idea_ids: tuple[str, ...] = ()
    selector_decision_id: str | None = None
    combination_plan_id: str | None = None
    ablation_arm_id: str | None = None


@dataclass(frozen=True)
class DiscoveryRunnerResult:
    """Returned by :func:`run_discovery_runner`."""

    run_dir: Path
    nodes: list[RunnerNode]
    selected: list[RunnerNode]
    prompt_context: dict[str, Any]
    summary_path: Path
    store_path: Path
    journal_path: Path
    search_controller_path: Path
    throughput_path: Path
    experiment_tree_path: Path
    automated_review_path: Path
    idea_paths: list[Path]
    selector_decision_path: Path | None
    combination_plan_path: Path | None
    task_packet_path: Path | None
    prompt_path: Path | None
    prompt_metadata_path: Path | None
    analysis_summary_path: Path | None = None
    solution_database_path: Path | None = None
    solution_database_index_path: Path | None = None
    manifest_path: Path | None = None
    gate_catalog_path: Path | None = None
    candidate_evidence_pack_path: Path | None = None
    context_pack_path: Path | None = None
    context_pack_hash: str | None = None
    analysis_evidence_pack_path: Path | None = None
    analysis_evidence_pack_hash: str | None = None


@dataclass(frozen=True)
class PlanningArtifactBundle:
    """Idea, selector, combination, prompt, and task artifacts."""

    ideas: list[IdeaRecord]
    idea_paths: list[Path]
    selector_decision: SelectorDecision | None
    selector_decision_path: Path | None
    combination_plan: IdeaCombinationPlan | None
    combination_plan_path: Path | None
    task_packet_bundle: TaskPacketArtifactBundle | None
    candidate_evidence_pack_path: Path | None = None
    candidate_evidence_pack_artifact_id: str | None = None
    candidate_evidence_budget_report: dict[str, Any] | None = None
    context_pack_path: Path | None = None
    context_pack_artifact_id: str | None = None
    context_pack_id: str | None = None
    context_pack_hash: str | None = None
    context_pack_budget_report: dict[str, Any] | None = None


@dataclass(frozen=True)
class CandidatePlanningContext:
    """Selector and combination lineage available to candidate generation."""

    idea_ids: tuple[str, ...] = ()
    parent_candidate_ids: tuple[str, ...] = ()
    selector_decision_id: str | None = None
    combination_plan_id: str | None = None
    ablation_arm_id: str | None = None
    preferred_representation: str | None = None

    @property
    def has_planning_lineage(self) -> bool:
        return bool(self.idea_ids or self.selector_decision_id or self.combination_plan_id)


class SearchStopDecision(BaseModel):
    """Deterministic controller decision for autonomous run termination."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    should_stop: bool
    reason: str
    evaluated_count: int
    scheduled_count: int = 0
    candidate_budget: int
    budget_remaining: int
    wall_clock_sec: float
    gpu_hours_used: float
    failure_rate: float | None = None
    consecutive_failures: int = 0
    no_improvement_batches: int = 0
    target_nn_candidates: int | None = None
    completed_nn_candidates: int | None = None
    remaining_nn_candidates: int | None = None
    target_nn_candidates_satisfied: bool | None = None


class SearchGateDecision(BaseModel):
    """Controller-owned gate request without evaluator semantic changes."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    requested_gate: str | None
    gate_execution_mode: GateExecutionMode = "cascade"
    reason: str
    gate_kind: str | None = None
    expensive_gate: bool = False
    promotion_gate: bool = False
    promotion_allowed: bool = False
    evaluator_default_cascade: bool = False


class SearchOperatorPlan(BaseModel):
    """Deterministic mutation/acquisition plan for a generated candidate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    sequence: int
    mutation_kind: str
    representation: str
    parent_ids: list[str] = Field(default_factory=list)
    acquisition_score: float
    reason: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class SearchCandidateDecision(BaseModel):
    """Candidate-level acquisition decision retained for auditability."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    sequence: int
    batch_index: int
    acquisition_score: float
    reason: str
    pending_candidate: bool
    gate_decision: SearchGateDecision
    operator_plan: SearchOperatorPlan | None = None


class SearchBatchPlan(BaseModel):
    """Controller batch plan used to schedule local evaluator work."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    batch_index: int
    evaluated_start: int
    scheduled_start: int
    planned_size: int
    batch_size: int
    gate_decision: SearchGateDecision
    stop_decision: SearchStopDecision


class CandidateMutationEngine(Protocol):
    """Pluggable source of candidate plans."""

    def make_candidate(
        self,
        *,
        sequence: int,
        discovery_config: DiscoveryConfig,
        store: CandidateStore,
        selector: DiversitySelector,
        controller_plan: SearchOperatorPlan | None = None,
    ) -> CandidatePlan:
        """Create or reuse a candidate for ``sequence``."""
        ...


EvaluateCandidateFn = Callable[..., DiscoveryEvaluateResult]

_BUILTIN_SEEDS: tuple[tuple[str, str, str], ...] = (
    ("builtin:no_order", "no_order", "Never ordering seed baseline."),
    ("builtin:base_stock", "base_stock", "Simple base-stock seed policy."),
    (
        "builtin:dynamic_threshold",
        "dynamic_threshold",
        "Simple lost-sales-reactive threshold seed policy.",
    ),
    ("builtin:ss_policy", "ss_policy_adapter", "Configured (s, S) baseline adapter seed."),
)
_POLICY_TEMPLATE_REPRESENTATIONS = ("action_scale_probe",)
_MUTATION_KINDS = (
    "param_mutation",
    "template_mutation",
    "config_search",
    "repair",
    "llm_edit",
)
_EXPENSIVE_GATE_KINDS = {
    "ts1_validation_ranking",
    TS2_PASS_THROUGH_GATE_KIND,
    "held_out_promotion",
    "champion_bakeoff",
}
_PROMOTION_GATE_KINDS = {"held_out_promotion", "champion_bakeoff"}
_NN_POLICY_SEARCH_REPRESENTATIONS = frozenset(
    {"centralized_mlp", "decentralized_mlp", "gnn_policy"}
)
_NN_IMPLEMENTATION_MECHANISMS = frozenset(
    {"agent_candidate", "trainable_module", "trained_checkpoint"}
)
_TRAINED_NN_IMPLEMENTATION_MECHANISMS = frozenset({"trainable_module", "trained_checkpoint"})
_NN_SOURCE_KINDS = frozenset({"agent_candidate", "trainable"})
_TS1_RANKING_GATE_KINDS = frozenset({"ts1_search_ranking", "ts1_validation_ranking"})
_TS1_SCENARIO = "test_structure_1"


NNCandidateCountStatus = Literal[
    "completed",
    "attempted_failed",
    "non_counting",
    "artifact_missing",
    "artifact_invalid",
]


class NNCandidateArtifactEvidence(BaseModel):
    """Artifact-backed classification for one runner candidate.

    This is a workflow accounting record only. Score values and baseline
    comparisons remain evaluator-owned.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    candidate_id: str | None = None
    count_status: NNCandidateCountStatus
    counts_toward_target: bool
    attempted_candidate: bool
    terminal_ts1_outcome: bool
    reason: str
    source_kind: str
    family: str
    representation: str
    policy_search_representation: str
    action_format: str
    implementation_mechanism: str
    runner_status: str
    score_status: str | None = None
    seed_split: str | None = None
    scenario: str | None = None
    score_path: str | None = None
    candidate_record_path: str | None = None
    checkpoint_hash: str | None = None
    training_artifact_paths: dict[str, str] = Field(default_factory=dict)
    baseline_comparison_ids: list[str] = Field(default_factory=list)
    has_configured_baseline_comparison: bool = False
    has_trivial_policy_comparison: bool = False
    failure_category: str | None = None
    failure_reason: str | None = None
    diagnostics: list[ContractDiagnostic] = Field(default_factory=list)


class NNStudyProgress(BaseModel):
    """Persisted progress toward the configured artifact-backed TS1 NN target."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    target_nn_candidates: int = Field(gt=0)
    completed_count: int
    attempted_count: int
    failed_attempt_count: int
    remaining_count: int
    target_satisfied: bool
    completed_node_ids: list[str] = Field(default_factory=list)
    attempted_failed_node_ids: list[str] = Field(default_factory=list)
    non_counting_node_ids: list[str] = Field(default_factory=list)
    candidates: list[NNCandidateArtifactEvidence] = Field(default_factory=list)


class DeterministicSearchController:
    """Deterministic search controller for local discovery orchestration.

    The controller only selects candidate order, mutation operators, stopping
    points, and optional evaluator gate requests. It never constructs a
    simulator, changes evaluator scores, reads hidden promotion seeds, or
    modifies simulator semantics.
    """

    def __init__(
        self,
        *,
        discovery_config: DiscoveryConfig,
        automation_policy: DiscoveryAutomationConfig,
        gate_name: str | None,
        gate_execution_mode: GateExecutionMode,
        started_at: float,
        use_existing_promotion_candidate_pool: bool = False,
        ignore_existing_promotion_evidence: bool = False,
    ) -> None:
        self.discovery_config = discovery_config
        self.automation_policy = automation_policy
        self.gate_name = gate_name
        self.gate_execution_mode = gate_execution_mode
        self.started_at = started_at
        self.use_existing_promotion_candidate_pool = use_existing_promotion_candidate_pool
        self.ignore_existing_promotion_evidence = ignore_existing_promotion_evidence
        self.batch_plans: list[SearchBatchPlan] = []
        self.candidate_decisions: list[SearchCandidateDecision] = []
        self.stop_events: list[SearchStopDecision] = []

    def stop_decision(
        self,
        store: CandidateStore,
        *,
        scheduled_count: int = 0,
        record: bool = False,
    ) -> SearchStopDecision:
        evaluated_count = self._budget_evaluated_count(store)
        budget_remaining = max(
            0,
            self.automation_policy.candidate_budget - evaluated_count - scheduled_count,
        )
        wall_clock_sec = time.perf_counter() - self.started_at
        gpu_hours_used = _gpu_hours_used(store.nodes)
        failure_rate = _failure_rate(store.nodes)
        consecutive_failures = _consecutive_failures(store.nodes)
        no_improvement_batches = _no_improvement_batches(
            store.nodes,
            batch_size=self.automation_policy.batch_size,
        )
        nn_study_progress = build_nn_study_progress(
            self.discovery_config,
            store.nodes,
            run_dir=store.root,
        )
        target_nn_candidates_scheduled = (
            scheduled_count > 0
            and nn_study_progress.completed_count < nn_study_progress.target_nn_candidates
            and nn_study_progress.completed_count + scheduled_count
            >= nn_study_progress.target_nn_candidates
        )
        should_stop = False
        reason = "continue"

        if nn_study_progress.target_satisfied:
            should_stop = True
            reason = "target_nn_candidates_satisfied"
        elif target_nn_candidates_scheduled:
            should_stop = True
            reason = "target_nn_candidates_scheduled"
        elif budget_remaining <= 0:
            should_stop = True
            reason = "candidate_budget_reached"
        elif scheduled_count == 0 and self._gate_candidate_pool_exhausted(store):
            should_stop = True
            reason = "gate_candidate_pool_exhausted"
        elif (
            self.automation_policy.wall_clock_budget_sec is not None
            and wall_clock_sec >= self.automation_policy.wall_clock_budget_sec
        ):
            should_stop = True
            reason = "wall_clock_budget_reached"
        elif (
            self.automation_policy.gpu_hour_budget is not None
            and gpu_hours_used >= self.automation_policy.gpu_hour_budget
        ):
            should_stop = True
            reason = "gpu_hour_budget_reached"
        elif (
            self.automation_policy.max_failure_rate is not None
            and failure_rate is not None
            and failure_rate > self.automation_policy.max_failure_rate
        ):
            should_stop = True
            reason = "max_failure_rate_exceeded"
        elif (
            self.automation_policy.max_repeated_failures is not None
            and consecutive_failures >= self.automation_policy.max_repeated_failures
        ):
            should_stop = True
            reason = "max_repeated_failures_exceeded"
        elif (
            self.automation_policy.max_no_improvement_batches is not None
            and no_improvement_batches >= self.automation_policy.max_no_improvement_batches
        ):
            should_stop = True
            reason = "max_no_improvement_batches_exceeded"

        decision = SearchStopDecision(
            should_stop=should_stop,
            reason=reason,
            evaluated_count=evaluated_count,
            scheduled_count=scheduled_count,
            candidate_budget=self.automation_policy.candidate_budget,
            budget_remaining=budget_remaining,
            wall_clock_sec=wall_clock_sec,
            gpu_hours_used=gpu_hours_used,
            failure_rate=failure_rate,
            consecutive_failures=consecutive_failures,
            no_improvement_batches=no_improvement_batches,
            target_nn_candidates=nn_study_progress.target_nn_candidates,
            completed_nn_candidates=nn_study_progress.completed_count,
            remaining_nn_candidates=nn_study_progress.remaining_count,
            target_nn_candidates_satisfied=nn_study_progress.target_satisfied,
        )
        if record and should_stop:
            self.stop_events.append(decision)
        return decision

    def _budget_evaluated_count(self, store: CandidateStore) -> int:
        if not self._uses_existing_promotion_candidate_pool(store):
            return store.evaluated_count()
        if self.ignore_existing_promotion_evidence:
            return sum(
                1
                for decision in self.candidate_decisions
                if decision.gate_decision.requested_gate == self.gate_name
                and not decision.pending_candidate
            )
        return sum(
            1
            for node in store.nodes
            if node.evaluated and _node_score_seed_split(node) == "promotion"
        )

    def _gate_candidate_pool_exhausted(self, store: CandidateStore) -> bool:
        if not self._uses_existing_promotion_candidate_pool(store):
            return False
        return not _promotion_gate_reevaluation_candidates(
            store.nodes,
            scheduled_ids=set(),
            ignore_existing_promotion_evidence=self.ignore_existing_promotion_evidence,
        )

    def _uses_existing_promotion_candidate_pool(self, store: CandidateStore) -> bool:
        del store
        if self.gate_name is None or not self.use_existing_promotion_candidate_pool:
            return False
        return _gate_seed_split_for_name(self.discovery_config, self.gate_name) == "promotion"

    def plan_batch(
        self,
        store: CandidateStore,
        *,
        scheduled_count: int = 0,
    ) -> SearchBatchPlan:
        stop_decision = self.stop_decision(store, scheduled_count=scheduled_count)
        evaluated_start = self._budget_evaluated_count(store)
        batch_index = (evaluated_start + scheduled_count) // self.automation_policy.batch_size
        current_batch_used = (evaluated_start + scheduled_count) % self.automation_policy.batch_size
        planned_size = min(
            self.automation_policy.batch_size - current_batch_used,
            stop_decision.budget_remaining,
        )
        plan = SearchBatchPlan(
            batch_index=batch_index,
            evaluated_start=evaluated_start,
            scheduled_start=scheduled_count,
            planned_size=planned_size,
            batch_size=self.automation_policy.batch_size,
            gate_decision=self.gate_decision(store),
            stop_decision=stop_decision,
        )
        if not self.batch_plans or self.batch_plans[-1].model_dump(mode="json") != plan.model_dump(
            mode="json"
        ):
            self.batch_plans.append(plan)
        return plan

    def gate_decision(self, store: CandidateStore) -> SearchGateDecision:
        del store
        if self.gate_name is None:
            return SearchGateDecision(
                requested_gate=None,
                gate_execution_mode=self.gate_execution_mode,
                reason=(
                    "no explicit gate override; evaluator owns the configured cascade and "
                    "expensive-gate eligibility"
                ),
                evaluator_default_cascade=True,
            )

        gate_kind = _gate_kind_for_name(self.discovery_config, self.gate_name)
        return SearchGateDecision(
            requested_gate=self.gate_name,
            gate_execution_mode=self.gate_execution_mode,
            reason="explicit runner gate override; not autonomously selected by controller",
            gate_kind=gate_kind,
            expensive_gate=gate_kind in _EXPENSIVE_GATE_KINDS,
            promotion_gate=gate_kind in _PROMOTION_GATE_KINDS,
            promotion_allowed=self.automation_policy.allow_hidden_promotion_gates,
        )

    def select_pending_candidate(
        self,
        pending: list[RunnerNode],
        *,
        store: CandidateStore,
        batch_index: int,
        gate_decision: SearchGateDecision,
    ) -> RunnerNode:
        scored = [
            (self._pending_acquisition_score(node, store), node.sequence, node) for node in pending
        ]
        score, _, node = sorted(scored, key=lambda item: (-item[0], item[1]))[0]
        self.record_candidate_decision(
            node=node,
            batch_index=batch_index,
            acquisition_score=score,
            reason="pending_candidate_acquisition",
            gate_decision=gate_decision,
            pending_candidate=True,
        )
        return node

    def operator_plan(self, *, sequence: int, store: CandidateStore) -> SearchOperatorPlan:
        bootstrap = _bootstrap_operator_plan(sequence)
        if bootstrap is not None:
            return bootstrap

        representations = (
            _runner_smoke_template_representations(self.discovery_config)
            or self.discovery_config.candidate.policy_search_representations
            or self.discovery_config.candidate.representations
            or ["direct_policy"]
        )
        latest_unrepaired_failure = _latest_unrepaired_failure(store.nodes)
        if latest_unrepaired_failure is not None:
            representation = _allowed_or_default_representation(
                latest_unrepaired_failure.policy_search_representation,
                representations,
            )
            return SearchOperatorPlan(
                sequence=sequence,
                mutation_kind="repair",
                representation=representation,
                parent_ids=[latest_unrepaired_failure.node_id],
                acquisition_score=9.0,
                reason="repair_latest_unrepaired_failure",
                evidence={
                    "failed_node_id": latest_unrepaired_failure.node_id,
                    "failure_category": latest_unrepaired_failure.failure_category,
                },
            )

        representation_counts = Counter(
            node.policy_search_representation for node in store.nodes if node.evaluated
        )
        representation = sorted(
            representations,
            key=lambda item: (representation_counts.get(item, 0), representations.index(item)),
        )[0]
        mutation_idx = max(
            0,
            sequence - len(_BUILTIN_SEEDS) - len(_POLICY_TEMPLATE_REPRESENTATIONS),
        )
        mutation_kind = _MUTATION_KINDS[mutation_idx % len(_MUTATION_KINDS)]
        parent_ids = [
            node.node_id
            for node in sorted(
                [candidate for candidate in store.nodes if candidate.evaluated],
                key=_node_rank_key,
            )[:2]
        ]
        acquisition_score = 5.0 + max(
            0.0,
            3.0 - float(representation_counts.get(representation, 0)),
        )
        return SearchOperatorPlan(
            sequence=sequence,
            mutation_kind=mutation_kind,
            representation=representation,
            parent_ids=parent_ids,
            acquisition_score=acquisition_score,
            reason="diversity_balanced_mutation_cycle",
            evidence={
                "representation_counts": dict(sorted(representation_counts.items())),
                "mutation_idx": mutation_idx,
            },
        )

    def record_candidate_decision(
        self,
        *,
        node: RunnerNode,
        batch_index: int,
        acquisition_score: float,
        reason: str,
        gate_decision: SearchGateDecision,
        pending_candidate: bool,
        operator_plan: SearchOperatorPlan | None = None,
    ) -> SearchCandidateDecision:
        decision = SearchCandidateDecision(
            node_id=node.node_id,
            sequence=node.sequence,
            batch_index=batch_index,
            acquisition_score=acquisition_score,
            reason=reason,
            pending_candidate=pending_candidate,
            gate_decision=gate_decision,
            operator_plan=operator_plan,
        )
        self.candidate_decisions.append(decision)
        return decision

    def summary(self, *, store: CandidateStore, runtime_sec: float) -> dict[str, Any]:
        stop_decision = self.stop_decision(store)
        nn_study_progress = build_nn_study_progress(
            self.discovery_config,
            store.nodes,
            run_dir=store.root,
        )
        return {
            "schema_version": 1,
            "mode": "deterministic_search_controller",
            "gate_execution_mode": self.gate_execution_mode,
            "runtime_sec": runtime_sec,
            "batches_planned": len(self.batch_plans),
            "candidate_decisions": len(self.candidate_decisions),
            "stop_decision": stop_decision.model_dump(mode="json"),
            "nn_study_progress": nn_study_progress.model_dump(mode="json"),
            "promotion_blocking": self._promotion_blocking_summary(),
            "promotion_resume_policy": self._promotion_resume_policy_summary(),
        }

    def artifact_payload(
        self,
        *,
        store: CandidateStore,
        selected: list[RunnerNode],
        runtime_sec: float,
    ) -> dict[str, Any]:
        nn_study_progress = build_nn_study_progress(
            self.discovery_config,
            store.nodes,
            run_dir=store.root,
        )
        return {
            "schema_version": 1,
            "mode": "deterministic_search_controller",
            "gate_execution_mode": self.gate_execution_mode,
            "automation_policy": self.automation_policy.model_dump(mode="json"),
            "budgets": {
                "candidate_budget": self.automation_policy.candidate_budget,
                "wall_clock_budget_sec": self.automation_policy.wall_clock_budget_sec,
                "gpu_hour_budget": self.automation_policy.gpu_hour_budget,
                "batch_size": self.automation_policy.batch_size,
                "planning_interval": self.automation_policy.planning_interval,
            },
            "batch_plans": [plan.model_dump(mode="json") for plan in self.batch_plans],
            "candidate_decisions": [
                decision.model_dump(mode="json") for decision in self.candidate_decisions
            ],
            "stop_events": [event.model_dump(mode="json") for event in self.stop_events],
            "stop_decision": self.stop_decision(store).model_dump(mode="json"),
            "nn_study_progress": nn_study_progress.model_dump(mode="json"),
            "selected_node_ids": [node.node_id for node in selected],
            "promotion_blocking": self._promotion_blocking_summary(),
            "promotion_resume_policy": self._promotion_resume_policy_summary(),
            "seed_visibility": {
                "candidate_visible_splits": self.discovery_config.seeds.candidate_visible_splits,
                "hidden_promotion_policy": (
                    "promotion seed IDs and hidden stress scenarios are withheld from "
                    "controller artifacts and prompt context"
                ),
                "promotion_seed_ids_exposed": False,
            },
            "runtime_sec": runtime_sec,
        }

    def _pending_acquisition_score(self, node: RunnerNode, store: CandidateStore) -> float:
        evaluated_by_representation = Counter(
            candidate.policy_search_representation
            for candidate in store.nodes
            if candidate.evaluated
        )
        has_failures = any(candidate.status == "failed" for candidate in store.nodes)
        score = 1.0
        if evaluated_by_representation.get(node.policy_search_representation, 0) == 0:
            score += 4.0
        score += max(
            0.0,
            3.0 - float(evaluated_by_representation.get(node.policy_search_representation, 0)),
        )
        if node.mutation_kind == "repair" and has_failures:
            score += 2.0
        if node.source_kind == "template":
            score += 0.5
        return score

    def _promotion_blocking_summary(self) -> dict[str, Any]:
        return {
            "promotion_gate_kinds": sorted(_PROMOTION_GATE_KINDS),
            "allow_hidden_promotion_gates": self.automation_policy.allow_hidden_promotion_gates,
            "automated_promotion_gates_blocked": (
                not self.automation_policy.allow_hidden_promotion_gates
            ),
            "allow_pr_creation": self.automation_policy.allow_pr_creation,
            "allow_champion_status": self.automation_policy.allow_champion_status,
            "allow_human_decision_synthesis": (
                self.automation_policy.allow_human_decision_synthesis
            ),
        }

    def _promotion_resume_policy_summary(self) -> dict[str, Any]:
        return {
            "use_existing_promotion_candidate_pool": self.use_existing_promotion_candidate_pool,
            "ignore_existing_promotion_evidence": self.ignore_existing_promotion_evidence,
            "policy": (
                "existing search-candidate pool retained but prior promotion-split scores ignored"
                if self.ignore_existing_promotion_evidence
                else "default resume semantics"
            ),
        }


class CandidateStore:
    """Small JSON-backed candidate store for resumable discovery runs."""

    def __init__(self, root: Path, *, resume: bool = True) -> None:
        self.root = root
        self.candidates_dir = root / "candidates"
        self.evaluations_dir = root / "evaluations"
        self.path = root / "candidate_store.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.evaluations_dir.mkdir(parents=True, exist_ok=True)
        self.nodes: list[RunnerNode] = []
        if resume and self.path.exists():
            self._load()
        elif self.path.exists():
            self._write()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"candidate store must contain a JSON list: {self.path}")
        self.nodes = [self._node_for_runtime(RunnerNode(**item)) for item in raw]

    def _write(self) -> None:
        payload = [self._node_payload_for_storage(node) for node in self.nodes]
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def _node_payload_for_storage(self, node: RunnerNode) -> dict[str, Any]:
        payload = node.model_dump(mode="json")
        for field_name, kind, allow_directory, allow_missing in (
            ("candidate_ref", "candidate_snapshot", False, True),
            ("discovery_config_path", "discovery_config", False, False),
            ("score_path", "score", False, False),
            ("candidate_record_path", "candidate_record", False, False),
            ("run_dir", "evaluation_run_dir", True, False),
        ):
            value = payload.get(field_name)
            if value is None:
                continue
            payload[field_name] = normalize_artifact_path_for_storage(
                self.root,
                value,
                kind=kind,
                allow_directory=allow_directory,
                allow_missing=allow_missing,
            )
        return payload

    def _node_for_runtime(self, node: RunnerNode) -> RunnerNode:
        updates: dict[str, str | None] = {}
        for field_name, kind, allow_directory, allow_missing in (
            ("candidate_ref", "candidate_snapshot", False, True),
            ("discovery_config_path", "discovery_config", False, False),
            ("score_path", "score", False, False),
            ("candidate_record_path", "candidate_record", False, False),
            ("run_dir", "evaluation_run_dir", True, False),
        ):
            value = getattr(node, field_name)
            if value is None:
                continue
            relative = normalize_artifact_path_for_storage(
                self.root,
                value,
                kind=kind,
                allow_directory=allow_directory,
                allow_missing=allow_missing,
            )
            if relative is None or (relative == value and allow_missing):
                updates[field_name] = value
            else:
                updates[field_name] = str(self.root / relative)
        return node.model_copy(update=updates)

    def upsert(self, node: RunnerNode) -> None:
        runtime_node = self._node_for_runtime(node)
        for idx, existing in enumerate(self.nodes):
            if existing.node_id == runtime_node.node_id:
                self.nodes[idx] = runtime_node
                self._write()
                return
        self.nodes.append(runtime_node)
        self.nodes.sort(key=lambda candidate: candidate.sequence)
        self._write()

    def get(self, node_id: str) -> RunnerNode | None:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None

    def pending(self) -> list[RunnerNode]:
        return [node for node in self.nodes if not node.evaluated]

    def evaluated_count(self) -> int:
        return sum(1 for node in self.nodes if node.evaluated)

    def next_sequence(self) -> int:
        if not self.nodes:
            return 0
        return max(node.sequence for node in self.nodes) + 1

    def evaluation_dir(self, node: RunnerNode) -> Path:
        return self.evaluations_dir / node.node_id


class DiscoveryJournal:
    """Append-only JSONL journal for runner decisions and evaluator outcomes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {
            "schema_version": 1,
            "timestamp": datetime.now(UTC).isoformat(),
            "event_type": event_type,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True))
            f.write("\n")


class DiversitySelector:
    """Select retained candidates while preserving representation diversity."""

    def __init__(self, *, retention_limit: int = 12) -> None:
        if retention_limit <= 0:
            raise ValueError("retention_limit must be positive")
        self.retention_limit = retention_limit

    def select(self, nodes: list[RunnerNode], *, limit: int | None = None) -> list[RunnerNode]:
        selected_limit = limit or self.retention_limit
        evaluated = [node for node in nodes if node.evaluated]
        if not evaluated:
            return []

        by_key: dict[str, list[RunnerNode]] = {}
        for node in evaluated:
            by_key.setdefault(node.diversity_key, []).append(node)
        for group in by_key.values():
            group.sort(key=_node_rank_key)

        selected: list[RunnerNode] = []
        seen: set[str] = set()
        for key in sorted(by_key):
            node = by_key[key][0]
            selected.append(node)
            seen.add(node.node_id)
            if len(selected) >= selected_limit:
                return selected

        for node in sorted(evaluated, key=_node_rank_key):
            if node.node_id in seen:
                continue
            selected.append(node)
            seen.add(node.node_id)
            if len(selected) >= selected_limit:
                break
        return selected


class StubMutationEngine:
    """Deterministic smoke-template engine for explicitly smoke-only discovery tiers."""

    def make_candidate(
        self,
        *,
        sequence: int,
        discovery_config: DiscoveryConfig,
        store: CandidateStore,
        selector: DiversitySelector,
        controller_plan: SearchOperatorPlan | None = None,
    ) -> CandidatePlan:
        if sequence < len(_BUILTIN_SEEDS):
            candidate_ref, representation, hypothesis = _BUILTIN_SEEDS[sequence]
            return CandidatePlan(
                node_id=_node_id(sequence, representation, "seed"),
                sequence=sequence,
                generation=0,
                candidate_ref=candidate_ref,
                source_kind="builtin",
                family=discovery_config.candidate.family,
                representation=representation,
                policy_search_representation=representation,
                action_format="simulator_action",
                implementation_mechanism="builtin_policy",
                mutation_kind="seed",
                parent_ids=[],
                diversity_key=representation,
                hypothesis=hypothesis,
            )

        template_idx = sequence - len(_BUILTIN_SEEDS)
        smoke_representations = _runner_smoke_template_representations(discovery_config)
        if not smoke_representations:
            raise ValueError(
                "default discovery runner cannot generate non-smoke TS1 candidates; "
                "provide accepted agent-candidate/trained candidate artifacts or use an "
                "explicit smoke representation such as action_scale_probe"
            )
        if template_idx < len(smoke_representations):
            representation = smoke_representations[template_idx]
            return self._write_candidate(
                sequence=sequence,
                generation=0,
                discovery_config=discovery_config,
                store=store,
                representation=representation,
                mutation_kind="seed",
                parent_ids=[],
                raw_action_value=-0.25 + template_idx * 0.25,
                hypothesis=f"Seed {representation} template emitting evaluator-decoded actions.",
            )

        mutation_idx = template_idx - len(smoke_representations)
        representations = smoke_representations
        planning_context = _candidate_planning_context_for(
            discovery_config,
            store.root,
            mutation_idx,
        )
        representation = planning_context.preferred_representation or (
            controller_plan.representation
            if controller_plan is not None
            else representations[mutation_idx % len(representations)]
        )
        base_mutation_kind = (
            controller_plan.mutation_kind
            if controller_plan is not None
            else _MUTATION_KINDS[mutation_idx % len(_MUTATION_KINDS)]
        )
        mutation_kind = _planned_mutation_kind(
            base_mutation_kind=base_mutation_kind,
            planning_context=planning_context,
        )
        parents = self._parents_for_mutation(
            store,
            selector,
            mutation_kind,
            planning_context=planning_context,
            controller_plan=controller_plan,
        )
        raw_action_value = -2.0 + 0.05 * (mutation_idx % 80)
        generation = 1 + mutation_idx // max(1, len(representations))
        return self._write_candidate(
            sequence=sequence,
            generation=generation,
            discovery_config=discovery_config,
            store=store,
            representation=representation,
            mutation_kind=mutation_kind,
            parent_ids=parents,
            raw_action_value=raw_action_value,
            hypothesis=_mutation_hypothesis(
                mutation_kind,
                representation,
                planning_context=planning_context,
            ),
            idea_ids=list(planning_context.idea_ids),
            selector_decision_id=planning_context.selector_decision_id,
            combination_plan_id=planning_context.combination_plan_id,
            ablation_arm_id=planning_context.ablation_arm_id,
            controller_plan=controller_plan,
        )

    def _parents_for_mutation(
        self,
        store: CandidateStore,
        selector: DiversitySelector,
        mutation_kind: str,
        *,
        planning_context: CandidatePlanningContext | None = None,
        controller_plan: SearchOperatorPlan | None = None,
    ) -> list[str]:
        if planning_context is not None and planning_context.parent_candidate_ids:
            return list(planning_context.parent_candidate_ids[:2])
        if controller_plan is not None and controller_plan.parent_ids:
            return list(controller_plan.parent_ids[:2])
        if mutation_kind == "repair":
            failed = [node for node in store.nodes if node.status == "failed"]
            if failed:
                return [sorted(failed, key=lambda node: node.sequence)[-1].node_id]
        return [node.node_id for node in selector.select(store.nodes, limit=2)]

    def _write_candidate(
        self,
        *,
        sequence: int,
        generation: int,
        discovery_config: DiscoveryConfig,
        store: CandidateStore,
        representation: str,
        mutation_kind: str,
        parent_ids: list[str],
        raw_action_value: float,
        hypothesis: str,
        idea_ids: list[str] | None = None,
        selector_decision_id: str | None = None,
        combination_plan_id: str | None = None,
        ablation_arm_id: str | None = None,
        controller_plan: SearchOperatorPlan | None = None,
    ) -> CandidatePlan:
        node_id = _node_id(sequence, representation, mutation_kind)
        path = store.candidates_dir / f"{node_id}.py"
        if representation not in SMOKE_ONLY_REPRESENTATIONS:
            raise ValueError(
                "default discovery runner can only render smoke-only representations; "
                f"got {representation!r}"
            )
        action_format = "raw_representation"
        implementation_mechanism = (
            "action_scale_probe" if representation == "action_scale_probe" else "smoke_template"
        )
        action_value = (
            raw_action_value
            if action_format == "raw_representation"
            else max(0.0, raw_action_value)
        )
        metadata = {
            "family": discovery_config.candidate.family,
            "representation": representation,
            "policy_search_representation": representation,
            "action_format": action_format,
            "implementation_mechanism": implementation_mechanism,
            "hypothesis": hypothesis,
            "mdp_declaration": _candidate_mdp_declaration(),
            "allowed_imports": discovery_config.candidate.allowed_imports,
            "mutation_scope": discovery_config.candidate.mutation_scope,
            "device": _candidate_expected_device(discovery_config),
            "budgets": _candidate_budget_declaration(discovery_config),
            "preflight_budget": candidate_preflight_budget(discovery_config).model_dump(
                mode="json"
            ),
            "execution_budget": candidate_execution_budget(discovery_config).model_dump(
                mode="json"
            ),
            "idea_ids": idea_ids or [],
            "selector_decision_id": selector_decision_id,
            "combination_plan_id": combination_plan_id,
            "ablation_arm_id": ablation_arm_id,
            "lineage": {
                "parent_ids": parent_ids,
                "mutation_kind": mutation_kind,
                "idea_ids": idea_ids or [],
                "selector_decision_id": selector_decision_id,
                "combination_plan_id": combination_plan_id,
                "ablation_arm_id": ablation_arm_id,
            },
            "search_controller_plan": (
                controller_plan.model_dump(mode="json") if controller_plan is not None else None
            ),
            "candidate_config": {
                "action_value": action_value,
                "action_format": action_format,
                "implementation_mechanism": implementation_mechanism,
                "mutation_kind": mutation_kind,
                "idea_ids": idea_ids or [],
                "selector_decision_id": selector_decision_id,
                "combination_plan_id": combination_plan_id,
                "ablation_arm_id": ablation_arm_id,
            },
        }
        path.write_text(
            _render_candidate_source(metadata=metadata, action_value=action_value),
            encoding="utf-8",
        )
        scan = scan_candidate_file(path, discovery_config.candidate)
        if not scan.passed:
            raise ValueError(
                f"runner-generated candidate failed static scan: {path}: {scan.failure_reason()}"
            )
        return CandidatePlan(
            node_id=node_id,
            sequence=sequence,
            generation=generation,
            candidate_ref=str(path),
            source_kind="template" if mutation_kind == "seed" else "mutation",
            family=discovery_config.candidate.family,
            representation=representation,
            policy_search_representation=representation,
            action_format=action_format,
            implementation_mechanism=implementation_mechanism,
            mutation_kind=mutation_kind,
            parent_ids=parent_ids,
            diversity_key=representation,
            hypothesis=hypothesis,
            idea_ids=tuple(idea_ids or ()),
            selector_decision_id=selector_decision_id,
            combination_plan_id=combination_plan_id,
            ablation_arm_id=ablation_arm_id,
        )


def _resolve_automation_policy(
    discovery_config: DiscoveryConfig,
    *,
    max_candidates: int | None,
    automation_overrides: dict[str, Any] | None,
) -> DiscoveryAutomationConfig:
    """Merge YAML automation policy with additive CLI/runtime overrides."""
    raw = discovery_config.automation.model_dump(mode="python")
    updates = {
        key: value for key, value in (automation_overrides or {}).items() if value is not None
    }
    if max_candidates is not None:
        updates["candidate_budget"] = max_candidates
    raw.update(updates)
    return DiscoveryAutomationConfig(**raw)


def _resolve_gate_execution_mode(
    *,
    gate_execution_mode: GateExecutionMode | None,
    cascade: bool | None,
) -> GateExecutionMode:
    if gate_execution_mode is None:
        return "single_gate" if cascade is False else "cascade"
    if cascade is not None:
        cascade_mode: GateExecutionMode = "cascade" if cascade else "single_gate"
        if cascade_mode != gate_execution_mode:
            raise ValueError(
                "gate_execution_mode conflicts with legacy cascade override: "
                f"{gate_execution_mode!r} vs cascade={cascade!r}"
            )
    return gate_execution_mode


def _legacy_cascade_override(
    *,
    gate_execution_mode: GateExecutionMode,
    cascade: bool | None,
) -> bool | None:
    if cascade is not None:
        return cascade
    if gate_execution_mode == "single_gate":
        return False
    return None


def run_discovery_runner(
    discovery_config_path: Path,
    *,
    output: Path,
    max_candidates: int | None = None,
    gate_name: str | None = None,
    gate_execution_mode: GateExecutionMode | None = None,
    cascade: bool | None = None,
    resume: bool = True,
    max_workers: int = 1,
    automation_overrides: dict[str, Any] | None = None,
    selector: DiversitySelector | None = None,
    mutation_engine: CandidateMutationEngine | None = None,
    evaluate_fn: EvaluateCandidateFn = run_discover_evaluate,
    agent_executor: AgentWorkflowExecutorProtocol | None = None,
) -> DiscoveryRunnerResult:
    """Run a resumable candidate loop with optional local concurrency.

    The resolved automation policy's ``candidate_budget`` counts evaluated
    candidates. For explicit promotion gates on a resumed run, the budget counts
    promotion-split evaluator evidence for retained finalists rather than all
    historical TS1 search evaluations. If a previous store is present and
    ``resume`` is true, already evaluated nodes are retained and only missing
    work is scheduled.
    ``max_workers`` controls local evaluator concurrency; it does not change
    simulator, seed, scoring, or artifact semantics.
    """
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    start = time.perf_counter()
    discovery_config = load_discovery_config(discovery_config_path)
    automation_policy = _resolve_automation_policy(
        discovery_config,
        max_candidates=max_candidates,
        automation_overrides=automation_overrides,
    )
    resolved_gate_execution_mode = _resolve_gate_execution_mode(
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
    )
    legacy_cascade_override = _legacy_cascade_override(
        gate_execution_mode=resolved_gate_execution_mode,
        cascade=cascade,
    )
    candidate_budget = automation_policy.candidate_budget
    clean_promotion_gate_resume = (
        not resume
        and gate_name is not None
        and _gate_seed_split_for_name(discovery_config, gate_name) == "promotion"
        and (output / "candidate_store.json").exists()
    )
    store = CandidateStore(
        output,
        resume=True if clean_promotion_gate_resume else resume,
    )
    journal = DiscoveryJournal(output / "journal.jsonl")
    active_selector = selector or DiversitySelector()
    active_mutation_engine = mutation_engine or StubMutationEngine()
    search_controller = DeterministicSearchController(
        discovery_config=discovery_config,
        automation_policy=automation_policy,
        gate_name=gate_name,
        gate_execution_mode=resolved_gate_execution_mode,
        started_at=start,
        use_existing_promotion_candidate_pool=bool(store.nodes),
        ignore_existing_promotion_evidence=clean_promotion_gate_resume,
    )
    existing_evaluated = store.evaluated_count()
    gpu_visibility = _gpu_visibility_metadata()
    journal.append(
        "runner_started",
        {
            "discovery_config": str(discovery_config_path),
            "max_candidates": candidate_budget,
            "automation_policy": automation_policy.model_dump(mode="json"),
            "gate_name": gate_name,
            "gate_execution_mode": resolved_gate_execution_mode,
            "cascade": legacy_cascade_override,
            "resume": resume,
            "clean_promotion_gate_resume": clean_promotion_gate_resume,
            "max_workers": max_workers,
            "existing_evaluated": existing_evaluated,
            "gpu_visibility": gpu_visibility,
        },
    )

    executor_type = _run_local_evaluation_loop(
        discovery_config_path=discovery_config_path,
        discovery_config=discovery_config,
        store=store,
        journal=journal,
        max_candidates=candidate_budget,
        search_controller=search_controller,
        max_workers=max_workers,
        selector=active_selector,
        mutation_engine=active_mutation_engine,
        evaluate_fn=evaluate_fn,
        gate_execution_mode=resolved_gate_execution_mode,
        cascade=legacy_cascade_override,
    )

    selected = active_selector.select(store.nodes)
    experiment_tree = build_experiment_tree_from_runner(
        discovery_config,
        discovery_config_path=discovery_config_path,
        root=output,
        nodes=store.nodes,
        selected=selected,
        gate_name=gate_name,
        resume=resume,
        journal=journal,
    )
    automated_review = review_experiment_tree(experiment_tree)
    automated_review_path = write_automated_review_report(output, automated_review)
    journal.append(
        "automated_review_completed",
        {
            "status": automated_review.status,
            "finding_count": len(automated_review.findings),
            "review_path": str(automated_review_path),
        },
    )
    planning_artifacts = _run_agent_planning_artifacts(
        discovery_config=discovery_config,
        discovery_config_path=discovery_config_path,
        run_dir=output,
        selected=selected,
        journal=journal,
        agent_executor=agent_executor,
    )
    prompt_context = build_prompt_context(discovery_config, store.nodes, selected)
    runtime_sec = time.perf_counter() - start
    nn_study_progress = build_nn_study_progress(
        discovery_config,
        store.nodes,
        run_dir=output,
    )
    search_controller_summary = search_controller.summary(store=store, runtime_sec=runtime_sec)
    search_controller_path = output / "search_controller.json"
    _write_search_controller_artifact(
        search_controller_path,
        search_controller.artifact_payload(
            store=store,
            selected=selected,
            runtime_sec=runtime_sec,
        ),
        discovery_config=discovery_config,
    )
    search_controller_summary["artifact_path"] = str(search_controller_path)
    throughput = _build_throughput_summary(
        discovery_config=discovery_config,
        nodes=store.nodes,
        selected=selected,
        max_candidates=candidate_budget,
        automation_policy=automation_policy,
        existing_evaluated=existing_evaluated,
        max_workers=max_workers,
        executor_type=executor_type,
        runtime_sec=runtime_sec,
        gpu_visibility=gpu_visibility,
        search_controller_summary=search_controller_summary,
        nn_study_progress=nn_study_progress,
    )
    throughput_path = output / "throughput_summary.json"
    _write_json(throughput_path, throughput)
    gate_catalog_path = output / "discovery_gate_catalog.json"
    _write_json(gate_catalog_path, build_gate_catalog(discovery_config))
    summary_path = output / "run_summary.json"
    automation_controls = _automation_controls(
        store=store,
        automation_policy=automation_policy,
        max_workers=max_workers,
        selector_decision=planning_artifacts.selector_decision,
        search_controller_summary=search_controller_summary,
        nn_study_progress=nn_study_progress,
    )
    task_packet_artifacts = {
        "task_packet_path": (
            str(planning_artifacts.task_packet_bundle.task_packet_path)
            if planning_artifacts.task_packet_bundle is not None
            else None
        ),
        "prompt_path": (
            str(planning_artifacts.task_packet_bundle.prompt_path)
            if planning_artifacts.task_packet_bundle is not None
            else None
        ),
        "prompt_metadata_path": (
            str(planning_artifacts.task_packet_bundle.prompt_metadata_path)
            if planning_artifacts.task_packet_bundle is not None
            else None
        ),
    }
    summary_payload = {
        "schema_version": 1,
        "discovery_config": str(discovery_config_path),
        "run_dir": str(output),
        "max_candidates": candidate_budget,
        "automation_policy": automation_policy.model_dump(mode="json"),
        "gate_execution_mode": resolved_gate_execution_mode,
        "clean_promotion_gate_resume": clean_promotion_gate_resume,
        "evaluated_count": store.evaluated_count(),
        "passed_count": sum(1 for node in store.nodes if node.status == "passed"),
        "failed_count": sum(1 for node in store.nodes if node.status == "failed"),
        "nn_study_progress": nn_study_progress.model_dump(mode="json"),
        "selected_node_ids": [node.node_id for node in selected],
        "prompt_context": prompt_context,
        "experiment_tree_path": str(experiment_tree.path),
        "automated_review_path": str(automated_review_path),
        "automated_review_status": automated_review.status,
        "gate_catalog_path": str(gate_catalog_path),
        "search_controller_path": str(search_controller_path),
        "search_controller": search_controller_summary,
        "throughput_summary_path": str(throughput_path),
        "throughput": throughput,
        "planning_artifacts": {
            "idea_paths": [str(path) for path in planning_artifacts.idea_paths],
            "selected_idea_ids": (
                planning_artifacts.selector_decision.selected_idea_ids
                if planning_artifacts.selector_decision is not None
                else []
            ),
            "selector_decision_path": (
                str(planning_artifacts.selector_decision_path)
                if planning_artifacts.selector_decision_path is not None
                else None
            ),
            "combination_plan_path": (
                str(planning_artifacts.combination_plan_path)
                if planning_artifacts.combination_plan_path is not None
                else None
            ),
            "candidate_evidence_pack_path": (
                str(planning_artifacts.candidate_evidence_pack_path)
                if planning_artifacts.candidate_evidence_pack_path is not None
                else None
            ),
            "candidate_evidence_pack_artifact_id": (
                planning_artifacts.candidate_evidence_pack_artifact_id
            ),
            "candidate_evidence_budget_report": (
                planning_artifacts.candidate_evidence_budget_report
            ),
            "context_pack_path": (
                str(planning_artifacts.context_pack_path)
                if planning_artifacts.context_pack_path is not None
                else None
            ),
            "context_pack_artifact_id": planning_artifacts.context_pack_artifact_id,
            "context_pack_id": planning_artifacts.context_pack_id,
            "context_pack_hash": planning_artifacts.context_pack_hash,
            "context_pack_budget_report": planning_artifacts.context_pack_budget_report,
        },
        "task_packet_artifacts": task_packet_artifacts,
        "automation_controls": automation_controls,
        "runtime_sec": runtime_sec,
    }
    _write_run_summary(summary_path, summary_payload, discovery_config=discovery_config)
    from inventory_lab.discovery.analysis import run_discover_analyze

    analysis_result = run_discover_analyze(
        output,
        agent_executor=agent_executor,
    )
    analysis_artifacts = {
        "analysis_summary_path": str(analysis_result.summary_path),
        "solution_database_path": str(analysis_result.solution_database.database_path),
        "solution_database_index_path": str(analysis_result.solution_database.index_path),
        "analysis_report_paths": [str(path) for path in analysis_result.analysis_report_paths],
        "analysis_evidence_pack_path": (
            str(analysis_result.analysis_evidence_pack_path)
            if analysis_result.analysis_evidence_pack_path is not None
            else None
        ),
        "analysis_evidence_pack_artifact_id": (analysis_result.analysis_evidence_pack_artifact_id),
        "analysis_evidence_pack_id": analysis_result.analysis_evidence_pack_id,
        "analysis_evidence_pack_hash": analysis_result.analysis_evidence_pack_hash,
        "analysis_evidence_budget_report": analysis_result.analysis_evidence_budget_report,
    }
    summary_payload["analysis_artifacts"] = analysis_artifacts
    manifest_path = output / "manifest.json"
    summary_payload["manifest_path"] = str(manifest_path)
    _write_runner_manifest(
        manifest_path=manifest_path,
        discovery_config_path=discovery_config_path,
        discovery_config=discovery_config,
        run_dir=output,
        summary_payload=summary_payload,
        nodes=store.nodes,
        selected=selected,
        prompt_context=prompt_context,
        artifact_paths={
            "run_summary": str(summary_path),
            "candidate_store": str(store.path),
            "journal": str(journal.path),
            "search_controller": str(search_controller_path),
            "throughput_summary": str(throughput_path),
            "experiment_tree": str(experiment_tree.path),
            "automated_review": str(automated_review_path),
            "discovery_gate_catalog": str(gate_catalog_path),
            "candidate_evidence_pack": (
                str(planning_artifacts.candidate_evidence_pack_path)
                if planning_artifacts.candidate_evidence_pack_path is not None
                else None
            ),
            "context_pack": (
                str(planning_artifacts.context_pack_path)
                if planning_artifacts.context_pack_path is not None
                else None
            ),
            "analysis_evidence_pack": (
                str(analysis_result.analysis_evidence_pack_path)
                if analysis_result.analysis_evidence_pack_path is not None
                else None
            ),
            "analysis_summary": str(analysis_result.summary_path),
            "solution_database": str(analysis_result.solution_database.database_path),
            "solution_database_index": str(analysis_result.solution_database.index_path),
        },
    )
    _write_run_summary(summary_path, summary_payload, discovery_config=discovery_config)
    journal.append(
        "runner_finished",
        {
            "evaluated_count": store.evaluated_count(),
            "selected_node_ids": [node.node_id for node in selected],
            "summary_path": str(summary_path),
            "manifest_path": str(manifest_path),
            "search_controller_path": str(search_controller_path),
            "throughput_summary_path": str(throughput_path),
            "selector_decision_path": (
                str(planning_artifacts.selector_decision_path)
                if planning_artifacts.selector_decision_path is not None
                else None
            ),
            "task_packet_path": (
                str(planning_artifacts.task_packet_bundle.task_packet_path)
                if planning_artifacts.task_packet_bundle is not None
                else None
            ),
            "candidate_evidence_pack_path": (
                str(planning_artifacts.candidate_evidence_pack_path)
                if planning_artifacts.candidate_evidence_pack_path is not None
                else None
            ),
            "context_pack_path": (
                str(planning_artifacts.context_pack_path)
                if planning_artifacts.context_pack_path is not None
                else None
            ),
            "context_pack_hash": planning_artifacts.context_pack_hash,
            "analysis_evidence_pack_path": (
                str(analysis_result.analysis_evidence_pack_path)
                if analysis_result.analysis_evidence_pack_path is not None
                else None
            ),
            "analysis_evidence_pack_hash": analysis_result.analysis_evidence_pack_hash,
            "analysis_summary_path": str(analysis_result.summary_path),
            "solution_database_path": str(analysis_result.solution_database.database_path),
            "nn_study_progress": nn_study_progress.model_dump(mode="json"),
        },
    )
    return DiscoveryRunnerResult(
        run_dir=output,
        nodes=list(store.nodes),
        selected=selected,
        prompt_context=prompt_context,
        summary_path=summary_path,
        store_path=store.path,
        journal_path=journal.path,
        search_controller_path=search_controller_path,
        throughput_path=throughput_path,
        experiment_tree_path=experiment_tree.path,
        automated_review_path=automated_review_path,
        idea_paths=planning_artifacts.idea_paths,
        selector_decision_path=planning_artifacts.selector_decision_path,
        combination_plan_path=planning_artifacts.combination_plan_path,
        task_packet_path=(
            planning_artifacts.task_packet_bundle.task_packet_path
            if planning_artifacts.task_packet_bundle is not None
            else None
        ),
        prompt_path=(
            planning_artifacts.task_packet_bundle.prompt_path
            if planning_artifacts.task_packet_bundle is not None
            else None
        ),
        prompt_metadata_path=(
            planning_artifacts.task_packet_bundle.prompt_metadata_path
            if planning_artifacts.task_packet_bundle is not None
            else None
        ),
        analysis_summary_path=analysis_result.summary_path,
        solution_database_path=analysis_result.solution_database.database_path,
        solution_database_index_path=analysis_result.solution_database.index_path,
        manifest_path=manifest_path,
        gate_catalog_path=gate_catalog_path,
        candidate_evidence_pack_path=planning_artifacts.candidate_evidence_pack_path,
        context_pack_path=planning_artifacts.context_pack_path,
        context_pack_hash=planning_artifacts.context_pack_hash,
        analysis_evidence_pack_path=analysis_result.analysis_evidence_pack_path,
        analysis_evidence_pack_hash=analysis_result.analysis_evidence_pack_hash,
    )


def run_ts2_pass_through(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    output: Path | None = None,
    evaluate_fn: EvaluateCandidateFn = run_discover_evaluate,
) -> TS2PassThroughManifest:
    """Evaluate every artifact-resolved TS1-passing NN candidate on TS2.

    This workflow is orchestration only. Candidate resolution comes from
    persisted TS1 artifacts, and every TS2 score is produced by the existing
    evaluator with the explicit ``ts2_scaled_stress`` single-gate request.
    """
    discovery_config = load_discovery_config(discovery_config_path)
    run_dir = Path(run_dir)
    output_dir = Path(output) if output is not None else run_dir / TS2_PASS_THROUGH_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    resolver = resolve_ts2_pass_through_candidates(run_dir)
    gate = _ts2_pass_through_gate(discovery_config)
    gate_kind_value = gate_kind(gate) if gate is not None else "missing"
    gate_target_value = (
        gate_target(discovery_config, gate)
        if gate is not None
        else {
            "scenario": None,
            "experiment": None,
            "primary_metric": discovery_config.target.primary_metric,
            "uses_gate_override": False,
        }
    )
    gate_action_shape_value = (
        gate_action_shape(discovery_config, gate) if gate is not None else None
    )
    gate_exclusion = _ts2_gate_exclusion(
        discovery_config,
        gate,
        gate_kind_value=gate_kind_value,
        gate_target_value=gate_target_value,
        gate_action_shape_value=gate_action_shape_value,
    )

    resolver_payload = resolver.model_dump(mode="json")
    _assert_runner_artifact_hides_promotion_seeds(
        discovery_config,
        resolver_payload,
        artifact_name=TS2_PASS_THROUGH_RESOLUTION_PATH,
    )
    resolution_path = output_dir / TS2_PASS_THROUGH_RESOLUTION_PATH
    _write_json(resolution_path, resolver_payload)

    candidate_results: list[TS2PassThroughCandidateResult] = []
    candidate_result_paths: dict[str, str] = {}
    for candidate in resolver.candidates:
        if candidate.resolver_status == "excluded":
            result = _ts2_exclusion_result(
                candidate,
                gate_name=TS2_PASS_THROUGH_GATE_NAME,
                gate_kind_value=gate_kind_value,
                gate_target_value=gate_target_value,
                gate_action_shape_value=gate_action_shape_value,
                reason=candidate.exclusion_reason or "non_ts1_terminal_score",
                message=candidate.exclusion_message or "candidate excluded by TS1 resolver",
            )
        elif gate_exclusion is not None:
            result = _ts2_exclusion_result(
                candidate,
                gate_name=TS2_PASS_THROUGH_GATE_NAME,
                gate_kind_value=gate_kind_value,
                gate_target_value=gate_target_value,
                gate_action_shape_value=gate_action_shape_value,
                reason=gate_exclusion[0],
                message=gate_exclusion[1],
            )
        else:
            if gate is None:
                raise ValueError("unreachable missing TS2 gate state")
            result = _evaluate_ts2_pass_through_candidate(
                discovery_config_path=discovery_config_path,
                discovery_config=discovery_config,
                gate=gate,
                candidate=candidate,
                run_dir=run_dir,
                output_dir=output_dir,
                evaluate_fn=evaluate_fn,
            )
        result_path = output_dir / candidate.node_id / TS2_PASS_THROUGH_RESULT_PATH
        result_payload = result.model_dump(mode="json")
        _assert_runner_artifact_hides_promotion_seeds(
            discovery_config,
            result_payload,
            artifact_name=f"{candidate.node_id}/{TS2_PASS_THROUGH_RESULT_PATH}",
        )
        _write_json(result_path, result_payload)
        result_ref = TS2PassThroughArtifactRef(
            kind="ts2_pass_through_result",
            path=_path_for_manifest(run_dir, result_path),
            node_ids=[candidate.node_id],
        )
        artifact_refs = _dedupe_ts2_manifest_refs([*result.artifact_refs, result_ref])
        result = result.model_copy(update={"artifact_refs": artifact_refs})
        result_payload = result.model_dump(mode="json")
        _assert_runner_artifact_hides_promotion_seeds(
            discovery_config,
            result_payload,
            artifact_name=f"{candidate.node_id}/{TS2_PASS_THROUGH_RESULT_PATH}",
        )
        _write_json(result_path, result_payload)
        candidate_results.append(result)
        candidate_result_paths[candidate.node_id] = _path_for_manifest(run_dir, result_path)

    counts = {
        "total": len(candidate_results),
        "selected_by_resolver": resolver.selected_count,
        "resolver_excluded": resolver.excluded_count,
        "passed": sum(1 for result in candidate_results if result.status == "passed"),
        "failed": sum(1 for result in candidate_results if result.status == "failed"),
        "excluded": sum(1 for result in candidate_results if result.status == "excluded"),
    }
    manifest_path = output_dir / TS2_PASS_THROUGH_MANIFEST_PATH
    artifact_paths: dict[str, Any] = {
        "manifest": _path_for_manifest(run_dir, manifest_path),
        "resolution": _path_for_manifest(run_dir, resolution_path),
        "candidate_results": candidate_result_paths,
    }
    redaction_audit = _ts2_pass_through_redaction_audit(
        discovery_config,
        {
            "resolver": resolver.model_dump(mode="json"),
            "candidate_results": [result.model_dump(mode="json") for result in candidate_results],
            "artifact_paths": artifact_paths,
        },
    )
    manifest = TS2PassThroughManifest(
        created_at=datetime.now(UTC).isoformat(),
        discovery_config_path=str(discovery_config_path),
        run_dir=str(run_dir),
        output_dir=str(output_dir),
        gate_name=TS2_PASS_THROUGH_GATE_NAME,
        gate_kind=gate_kind_value,
        gate_target=gate_target_value,
        gate_action_shape=gate_action_shape_value,
        candidate_store_path=str(run_dir / "candidate_store.json"),
        resolver=resolver,
        candidate_results=candidate_results,
        counts=counts,
        redaction_audit=redaction_audit,
        artifact_paths=artifact_paths,
    )
    _assert_runner_artifact_hides_promotion_seeds(
        discovery_config,
        manifest.model_dump(mode="json"),
        artifact_name=manifest_path.name,
    )
    _write_json(manifest_path, manifest.model_dump(mode="json"))

    tree_store = record_ts2_pass_through_experiment_tree(
        discovery_config,
        discovery_config_path=discovery_config_path,
        run_dir=run_dir,
        manifest=manifest,
    )
    review = review_experiment_tree(tree_store)
    review_path = write_automated_review_report(run_dir, review)
    _refresh_ts2_pass_through_run_summary(
        run_dir=run_dir,
        manifest=manifest,
        experiment_tree_path=tree_store.path,
        automated_review_path=review_path,
        discovery_config=discovery_config,
    )
    return manifest


def ts2_pass_through_artifact_contract() -> dict[str, str]:
    """Return the public TS2 pass-through artifact path contract."""
    return {
        "gate_name": TS2_PASS_THROUGH_GATE_NAME,
        "gate_kind": TS2_PASS_THROUGH_GATE_KIND,
        "scenario": TS2_PASS_THROUGH_SCENARIO,
        "action_shape": TS2_PASS_THROUGH_ACTION_SHAPE,
        "output_dir": TS2_PASS_THROUGH_OUTPUT_DIR,
        "manifest_path": TS2_PASS_THROUGH_MANIFEST_PATH,
        "manifest_relative_path": ts2_pass_through_manifest_relative_path(),
        "resolution_path": TS2_PASS_THROUGH_RESOLUTION_PATH,
        "result_path": TS2_PASS_THROUGH_RESULT_PATH,
        "candidate_result_relative_path_template": (
            ts2_pass_through_candidate_result_relative_path("{node_id}")
        ),
    }


def record_ts2_pass_through_experiment_tree(
    discovery_config: DiscoveryConfig,
    *,
    discovery_config_path: Path,
    run_dir: Path,
    manifest: TS2PassThroughManifest,
) -> ExperimentTreeStore:
    """Attach TS2 pass-through result records to the run experiment tree."""
    store = ExperimentTreeStore(run_dir, resume=True)
    gate = _ts2_pass_through_gate(discovery_config)
    if gate is None:
        return store
    by_node = {candidate.node_id: candidate for candidate in manifest.resolver.candidates}
    for result in manifest.candidate_results:
        candidate = by_node.get(result.node_id)
        if candidate is None:
            continue
        score_payload = _load_json_payload(result.ts2_score_path, base_dir=run_dir)
        gate_payloads = _load_evaluation_gate_payloads_for_ts2(score_payload, base_dir=run_dir)
        status: ExperimentNodeStatus
        if result.status == "passed":
            status = "passed"
        elif result.status == "failed":
            status = "failed"
        else:
            status = "blocked"
        node = ExperimentTreeNode(
            node_id=f"exp_ts2_pass_through_{result.node_id}",
            node_type="replication",
            status=status,
            candidate_node_id=result.node_id,
            evaluator_candidate_id=result.candidate_id,
            candidate_ref=result.candidate_ref,
            parent_node_ids=[f"exp_viability_{result.node_id}"],
            hypothesis=f"Run TS2 pass-through scaled stress for {result.node_id}.",
            command=(
                f"inventory-lab discover-evaluate {discovery_config_path} "
                f"--candidate {result.candidate_ref or '<excluded>'} "
                f"--gate {TS2_PASS_THROUGH_GATE_NAME} --single-gate"
            ),
            gate_name=TS2_PASS_THROUGH_GATE_NAME,
            seed_split=gate.seed_split,
            scenario=str(manifest.gate_target.get("scenario")),
            budget=_budget_from_gate(gate),
            stopping_criteria=_stopping_criteria("replication"),
            metrics=_ts2_float_metrics(score_payload.get("metrics", {})),
            baseline_comparisons=list(score_payload.get("baseline_comparisons", [])),
            evaluation_gate_result_ids=[
                str(payload.get("gate_result_id"))
                for payload in gate_payloads
                if isinstance(payload.get("gate_result_id"), str)
            ],
            pareto_vector=_ts2_pareto_vector_from_gate_payloads(gate_payloads),
            scoring_summary=_ts2_scoring_summary_from_gate_payloads(gate_payloads),
            artifact_paths=_compact_str_paths(
                {
                    "ts1_score": result.ts1_score_path,
                    "ts1_candidate_record": result.ts1_candidate_record_path,
                    "ts2_score": result.ts2_score_path,
                    "ts2_candidate_record": result.ts2_candidate_record_path,
                    "ts2_run_dir": result.ts2_run_dir,
                    "ts2_gate_artifact": result.ts2_gate_artifact_path,
                    "ts2_pass_through_manifest": manifest.artifact_paths.get("manifest"),
                }
            ),
            runtime_sec=result.runtime_sec,
            peak_memory_bytes=result.peak_memory_bytes,
            failure_category=(
                str(result.exclusion_reason)
                if result.status == "excluded"
                else _optional_text(score_payload.get("failure_category"))
            ),
            failure_reason=(
                result.exclusion_message
                if result.status == "excluded"
                else _optional_text(score_payload.get("failure_reason"))
            ),
        )
        store.upsert(node, replace=True)
    store.relink_children()
    return store


def _ts2_pass_through_gate(config: DiscoveryConfig) -> DiscoveryGateConfig | None:
    for gate in config.gates:
        if gate.name == TS2_PASS_THROUGH_GATE_NAME:
            return gate
    return None


def _ts2_gate_exclusion(
    config: DiscoveryConfig,
    gate: DiscoveryGateConfig | None,
    *,
    gate_kind_value: str,
    gate_target_value: dict[str, Any],
    gate_action_shape_value: str | None,
) -> tuple[TS2PassThroughExclusionReason, str] | None:
    del config
    if gate is None:
        return (
            "ts2_gate_not_configured",
            f"discovery config does not define {TS2_PASS_THROUGH_GATE_NAME}",
        )
    if gate_kind_value != TS2_PASS_THROUGH_GATE_KIND:
        return (
            "ts2_gate_target_mismatch",
            (
                f"{TS2_PASS_THROUGH_GATE_NAME} kind must be "
                f"{TS2_PASS_THROUGH_GATE_KIND}, got {gate_kind_value!r}"
            ),
        )
    if gate_target_value.get("scenario") != TS2_PASS_THROUGH_SCENARIO:
        return (
            "ts2_gate_target_mismatch",
            (
                f"{TS2_PASS_THROUGH_GATE_NAME} target.scenario must be "
                f"{TS2_PASS_THROUGH_SCENARIO}, got "
                f"{gate_target_value.get('scenario')!r}"
            ),
        )
    if gate_action_shape_value != TS2_PASS_THROUGH_ACTION_SHAPE:
        return (
            "ts2_gate_target_mismatch",
            (
                f"{TS2_PASS_THROUGH_GATE_NAME} action shape must be "
                f"{TS2_PASS_THROUGH_ACTION_SHAPE}, got {gate_action_shape_value!r}"
            ),
        )
    return None


def _evaluate_ts2_pass_through_candidate(
    *,
    discovery_config_path: Path,
    discovery_config: DiscoveryConfig,
    gate: DiscoveryGateConfig,
    candidate: TS2PassThroughResolvedCandidate,
    run_dir: Path,
    output_dir: Path,
    evaluate_fn: EvaluateCandidateFn,
) -> TS2PassThroughCandidateResult:
    candidate_output = output_dir / candidate.node_id
    if candidate.candidate_ref_for_cli is None:
        return _ts2_exclusion_result(
            candidate,
            gate_name=gate.name,
            gate_kind_value=gate_kind(gate),
            gate_target_value=gate_target(discovery_config, gate),
            gate_action_shape_value=gate_action_shape(discovery_config, gate),
            reason="candidate_ref_missing",
            message="candidate resolver did not provide a CLI candidate ref",
        )
    try:
        result = evaluate_fn(
            discovery_config_path,
            candidate=candidate.candidate_ref_for_cli,
            output=candidate_output,
            gate_name=gate.name,
            gate_execution_mode="single_gate",
        )
    except Exception as exc:
        return _ts2_exclusion_result(
            candidate,
            gate_name=gate.name,
            gate_kind_value=gate_kind(gate),
            gate_target_value=gate_target(discovery_config, gate),
            gate_action_shape_value=gate_action_shape(discovery_config, gate),
            reason="evaluation_exception",
            message=_redact_hidden_promotion_seed_text(
                f"{type(exc).__name__}: {exc}",
                discovery_config=discovery_config,
            ),
        )

    gate_artifact_path = _ts2_gate_artifact_path(result.score, gate.name)
    artifact_refs = list(candidate.artifact_refs)
    for kind, path in (
        ("ts2_score", result.score_path),
        ("ts2_candidate_record", result.candidate_record_path),
        ("ts2_gate_artifact", Path(gate_artifact_path) if gate_artifact_path else None),
        ("ts2_run_dir", result.run_dir),
    ):
        if path is None:
            continue
        ref = _ts2_manifest_artifact_ref(
            run_dir,
            path,
            kind=kind,
            node_ids=[candidate.node_id],
        )
        if ref is not None:
            artifact_refs.append(ref)
    primary_metric = result.score.metrics.get(result.score.primary_metric)
    return TS2PassThroughCandidateResult(
        node_id=candidate.node_id,
        candidate_id=result.score.candidate_id,
        status=result.score.status,
        gate_name=gate.name,
        gate_kind=gate_kind(gate),
        gate_target=gate_target(discovery_config, gate),
        gate_action_shape=gate_action_shape(discovery_config, gate),
        candidate_ref=candidate.candidate_ref_for_cli,
        ts1_score_path=candidate.score_path,
        ts1_candidate_record_path=candidate.candidate_record_path,
        ts2_score_path=_path_for_manifest(run_dir, result.score_path),
        ts2_candidate_record_path=_path_for_manifest(run_dir, result.candidate_record_path),
        ts2_run_dir=_path_for_manifest(run_dir, result.run_dir),
        ts2_gate_artifact_path=(
            _path_for_manifest(run_dir, Path(gate_artifact_path))
            if gate_artifact_path is not None
            else None
        ),
        primary_metric=float(primary_metric) if isinstance(primary_metric, int | float) else None,
        runtime_sec=result.score.runtime_sec,
        peak_memory_bytes=result.score.peak_memory_bytes,
        artifact_refs=_dedupe_ts2_manifest_refs(artifact_refs),
    )


def _ts2_exclusion_result(
    candidate: TS2PassThroughResolvedCandidate,
    *,
    gate_name: str,
    gate_kind_value: str,
    gate_target_value: dict[str, Any],
    gate_action_shape_value: str | None,
    reason: TS2PassThroughExclusionReason,
    message: str,
) -> TS2PassThroughCandidateResult:
    diagnostics = _ts2_result_diagnostics(
        candidate,
        reason=reason,
        message=message,
        gate_kind_value=gate_kind_value,
        gate_action_shape_value=gate_action_shape_value,
    )
    return TS2PassThroughCandidateResult(
        node_id=candidate.node_id,
        candidate_id=candidate.candidate_id,
        status="excluded",
        gate_name=gate_name,
        gate_kind=gate_kind_value,
        gate_target=gate_target_value,
        gate_action_shape=gate_action_shape_value,
        candidate_ref=candidate.candidate_ref_for_cli,
        ts1_score_path=candidate.score_path,
        ts1_candidate_record_path=candidate.candidate_record_path,
        exclusion_reason=reason,
        exclusion_message=message,
        artifact_refs=candidate.artifact_refs,
        diagnostics=diagnostics,
    )


def _ts2_result_diagnostics(
    candidate: TS2PassThroughResolvedCandidate,
    *,
    reason: TS2PassThroughExclusionReason,
    message: str,
    gate_kind_value: str,
    gate_action_shape_value: str | None,
) -> list[ContractDiagnostic]:
    diagnostics = list(candidate.diagnostics)
    code = f"TS2_EXCLUSION_{str(reason).upper()}"
    if any(diagnostic.code == code for diagnostic in diagnostics):
        return diagnostics
    diagnostics.append(
        contract_diagnostic(
            code=code,
            severity="error",
            classification_impact=(
                "blocked_environment"
                if reason == "evaluation_exception"
                else "blocked_artifact_contract"
            ),
            missing_or_invalid_field=_ts2_result_missing_field(
                reason,
                gate_kind_value=gate_kind_value,
                gate_action_shape_value=gate_action_shape_value,
            ),
            producer=_ts2_result_producer(reason),
            consumer="inventory-lab discover-ts2-pass-through",
            owner=_ts2_result_owner(reason),
            owning_contract="src/inventory_lab/discovery/models.py TS2PassThroughManifest",
            path_or_command=_ts2_result_path(candidate, reason),
            redacted_remediation_hint=_ts2_result_hint(reason, message),
        )
    )
    return diagnostics


def _ts2_result_missing_field(
    reason: TS2PassThroughExclusionReason,
    *,
    gate_kind_value: str,
    gate_action_shape_value: str | None,
) -> str:
    if reason == "ts2_gate_not_configured":
        return f"gates.{TS2_PASS_THROUGH_GATE_NAME}"
    if reason == "ts2_gate_target_mismatch":
        if gate_kind_value != TS2_PASS_THROUGH_GATE_KIND:
            return f"gates.{TS2_PASS_THROUGH_GATE_NAME}.kind"
        if gate_action_shape_value != TS2_PASS_THROUGH_ACTION_SHAPE:
            return f"gates.{TS2_PASS_THROUGH_GATE_NAME}.gate_action_shape"
        return f"gates.{TS2_PASS_THROUGH_GATE_NAME}.target"
    if reason == "candidate_ref_missing":
        return "TS2PassThroughResolvedCandidate.candidate_ref_for_cli"
    if reason == "evaluation_exception":
        return "discover-evaluate external/runtime contract"
    return f"TS2PassThroughResolvedCandidate.{reason}"


def _ts2_result_producer(reason: TS2PassThroughExclusionReason) -> str:
    if reason.startswith("ts2_gate"):
        return "configs/discovery/baseline.yaml"
    if reason == "evaluation_exception":
        return "inventory-lab discover-evaluate --gate ts2_scaled_stress"
    return "src/inventory_lab/discovery/selector.py resolve_ts2_pass_through_candidates"


def _ts2_result_owner(reason: TS2PassThroughExclusionReason) -> str:
    if reason.startswith("ts2_gate"):
        return "TS2 pass-through gate contract"
    if reason == "evaluation_exception":
        return "TS2 evaluator runtime contract"
    return "TS2 pass-through artifact contract"


def _ts2_result_path(
    candidate: TS2PassThroughResolvedCandidate,
    reason: TS2PassThroughExclusionReason,
) -> str:
    if reason.startswith("ts2_gate"):
        return TS2_PASS_THROUGH_GATE_NAME
    if reason == "candidate_ref_missing":
        return candidate.candidate_ref or "candidate_store.json"
    return candidate.score_path or candidate.candidate_record_path or "candidate_store.json"


def _ts2_result_hint(reason: TS2PassThroughExclusionReason, message: str) -> str:
    if reason == "ts2_gate_not_configured":
        return f"Restore the {TS2_PASS_THROUGH_GATE_NAME} gate before TS2 pass-through."
    if reason == "ts2_gate_target_mismatch":
        return (
            f"Set {TS2_PASS_THROUGH_GATE_NAME} to kind {TS2_PASS_THROUGH_GATE_KIND}, "
            f"scenario {TS2_PASS_THROUGH_SCENARIO}, and action shape "
            f"{TS2_PASS_THROUGH_ACTION_SHAPE}."
        )
    if reason == "candidate_ref_missing":
        return "Regenerate TS2 resolution with an artifact-backed candidate ref."
    if reason == "evaluation_exception":
        return (
            "Inspect the redacted TS2 evaluator exception and repair the missing runtime contract."
        )
    return message


def _ts2_gate_artifact_path(score: DiscoveryScore, gate_name: str) -> str | None:
    for key in (f"evaluation_gate_result_{gate_name}", "evaluation_gate_result"):
        value = score.artifacts.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _ts2_manifest_artifact_ref(
    run_dir: Path,
    path: Path,
    *,
    kind: str,
    node_ids: list[str],
) -> TS2PassThroughArtifactRef | None:
    file_hash = _file_sha256_for_runner_ref(path) if path.exists() and path.is_file() else None
    return TS2PassThroughArtifactRef(
        kind=kind,
        path=_path_for_manifest(run_dir, path),
        hash=file_hash,
        node_ids=node_ids,
    )


def _dedupe_ts2_manifest_refs(
    refs: Sequence[TS2PassThroughArtifactRef],
) -> list[TS2PassThroughArtifactRef]:
    by_key = {(ref.kind, ref.path, tuple(ref.node_ids), tuple(ref.record_ids)): ref for ref in refs}
    return [by_key[key] for key in sorted(by_key)]


def _path_for_manifest(run_dir: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _ts2_pass_through_redaction_audit(
    discovery_config: DiscoveryConfig,
    payload: dict[str, Any],
) -> dict[str, Any]:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    leaked = find_seed_id_leaks(payload, promotion.seed_ids)
    if leaked:
        raise ValueError(f"TS2 pass-through artifacts would leak hidden promotion seeds: {leaked}")
    return {
        "hidden_promotion_seed_ids_visible": False,
        "hidden_stress_details_in_candidate_context": False,
        "unsafe_surfaces": [],
        "scanned_artifact_kinds": [
            "ts2_pass_through_resolution",
            "ts2_pass_through_result",
            "ts2_pass_through_manifest",
        ],
    }


def _refresh_ts2_pass_through_run_summary(
    *,
    run_dir: Path,
    manifest: TS2PassThroughManifest,
    experiment_tree_path: Path,
    automated_review_path: Path,
    discovery_config: DiscoveryConfig,
) -> None:
    summary_path = run_dir / "run_summary.json"
    payload: dict[str, Any] = {}
    if summary_path.exists():
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            payload = raw
    payload["ts2_pass_through"] = {
        "manifest_path": manifest.artifact_paths.get("manifest"),
        "gate_name": manifest.gate_name,
        "gate_kind": manifest.gate_kind,
        "gate_target": manifest.gate_target,
        "gate_action_shape": manifest.gate_action_shape,
        "counts": manifest.counts,
        "candidate_result_paths": manifest.artifact_paths.get("candidate_results", {}),
        "redaction_audit": manifest.redaction_audit,
    }
    payload["experiment_tree_path"] = str(experiment_tree_path)
    payload["automated_review_path"] = str(automated_review_path)
    _write_run_summary(summary_path, payload, discovery_config=discovery_config)


def _load_json_payload(path: str | None, *, base_dir: Path) -> dict[str, Any]:
    if path is None:
        return {}
    file_path = _resolve_optional_artifact_path(base_dir, Path(path))
    if file_path is None:
        return {}
    if not file_path.exists() or file_path.is_dir():
        return {}
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _load_evaluation_gate_payloads_for_ts2(
    score_payload: dict[str, Any],
    *,
    base_dir: Path,
) -> list[dict[str, Any]]:
    artifacts = score_payload.get("artifacts", {})
    if not isinstance(artifacts, dict):
        return []
    payloads: list[dict[str, Any]] = []
    for key, value in artifacts.items():
        if not str(key).startswith("evaluation_gate_result") or not isinstance(value, str):
            continue
        path = _resolve_optional_artifact_path(base_dir, Path(value))
        if path is None:
            continue
        if not path.exists() or path.is_dir():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            payloads.append(raw)
    return payloads


def _resolve_optional_artifact_path(base_dir: Path, path: Path) -> Path | None:
    candidates = [path] if path.is_absolute() else [base_dir / path, path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else None


def _ts2_float_metrics(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    return {str(key): float(value) for key, value in raw.items() if isinstance(value, int | float)}


def _ts2_pareto_vector_from_gate_payloads(payloads: list[dict[str, Any]]) -> dict[str, float]:
    for payload in reversed(payloads):
        vector = payload.get("pareto_vector")
        if isinstance(vector, dict):
            return _ts2_float_metrics(vector)
    return {}


def _ts2_scoring_summary_from_gate_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    if not payloads:
        return {}
    latest = payloads[-1]
    return {
        "gate_result_id": latest.get("gate_result_id"),
        "gate_name": latest.get("gate_name"),
        "gate_kind": latest.get("gate_kind"),
        "component_kpis": latest.get("component_kpis", {}),
        "escalation_decision": latest.get("escalation_decision"),
    }


def _compact_str_paths(paths: Mapping[str, Any]) -> dict[str, str]:
    return {key: str(value) for key, value in paths.items() if value is not None}


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _file_sha256_for_runner_ref(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_agent_planning_artifacts(
    *,
    discovery_config: DiscoveryConfig,
    discovery_config_path: Path,
    run_dir: Path,
    selected: list[RunnerNode],
    journal: DiscoveryJournal,
    agent_executor: AgentWorkflowExecutorProtocol | None,
) -> PlanningArtifactBundle:
    from .ideas import run_discover_suggest
    from .planning import run_discover_plan_candidates

    idea_budget = max(1, min(4, len(selected) or 4))
    candidate_budget = max(1, min(4, len(selected) or 1))
    suggest_result = run_discover_suggest(
        discovery_config_path,
        output=run_dir,
        idea_budget=idea_budget,
        agent_executor=agent_executor,
    )
    journal.append(
        "agent_ideas_written",
        {
            "idea_count": len(suggest_result.ideas),
            "trace_path": str(suggest_result.agent_result.trace_path),
            "idea_paths": [str(path) for path in suggest_result.idea_paths],
            "agent_runtime": suggest_result.agent_result.agent_runtime,
        },
    )
    plan_result = run_discover_plan_candidates(
        discovery_config_path,
        run_dir=run_dir,
        idea_budget=idea_budget,
        candidate_budget=candidate_budget,
        combine=True,
        agent_executor=agent_executor,
    )
    journal.append(
        "agent_selector_decision_written",
        {
            "selector_decision_id": plan_result.selector_decision.selector_decision_id,
            "selected_idea_ids": plan_result.selector_decision.selected_idea_ids,
            "selected_candidate_ids": plan_result.selector_decision.selected_candidate_ids,
            "path": str(plan_result.selector_decision_path),
            "trace_path": str(plan_result.agent_result.trace_path),
            "candidate_evidence_pack_path": (
                str(plan_result.candidate_evidence_pack_path)
                if plan_result.candidate_evidence_pack_path is not None
                else None
            ),
            "candidate_evidence_pack_artifact_id": plan_result.candidate_evidence_pack_artifact_id,
            "context_pack_path": (
                str(plan_result.context_pack_path)
                if plan_result.context_pack_path is not None
                else None
            ),
            "context_pack_artifact_id": plan_result.context_pack_artifact_id,
            "context_pack_id": plan_result.context_pack_id,
            "context_pack_hash": plan_result.context_pack_hash,
            "agent_runtime": plan_result.agent_result.agent_runtime,
        },
    )
    if plan_result.combination_plan is not None:
        journal.append(
            "agent_combination_plan_written",
            {
                "combination_plan_id": plan_result.combination_plan.combination_plan_id,
                "idea_ids": plan_result.combination_plan.idea_ids,
                "path": str(plan_result.combination_plan_path),
            },
        )
    if plan_result.task_packet_bundle is not None:
        journal.append(
            "agent_task_packet_written",
            {
                "task_packet_id": plan_result.task_packet_bundle.task_packet.task_packet_id,
                "task_packet_path": str(plan_result.task_packet_bundle.task_packet_path),
                "prompt_path": str(plan_result.task_packet_bundle.prompt_path),
                "prompt_metadata_path": str(plan_result.task_packet_bundle.prompt_metadata_path),
            },
        )
    return PlanningArtifactBundle(
        ideas=suggest_result.ideas,
        idea_paths=suggest_result.idea_paths,
        selector_decision=plan_result.selector_decision,
        selector_decision_path=plan_result.selector_decision_path,
        combination_plan=plan_result.combination_plan,
        combination_plan_path=plan_result.combination_plan_path,
        task_packet_bundle=plan_result.task_packet_bundle,
        candidate_evidence_pack_path=plan_result.candidate_evidence_pack_path,
        candidate_evidence_pack_artifact_id=plan_result.candidate_evidence_pack_artifact_id,
        candidate_evidence_budget_report=plan_result.candidate_evidence_budget_report,
        context_pack_path=plan_result.context_pack_path,
        context_pack_artifact_id=plan_result.context_pack_artifact_id,
        context_pack_id=plan_result.context_pack_id,
        context_pack_hash=plan_result.context_pack_hash,
        context_pack_budget_report=plan_result.context_pack_budget_report,
    )


def _automation_controls(
    *,
    store: CandidateStore,
    automation_policy: DiscoveryAutomationConfig,
    max_workers: int,
    selector_decision: SelectorDecision | None,
    search_controller_summary: dict[str, Any] | None = None,
    nn_study_progress: NNStudyProgress | None = None,
) -> dict[str, Any]:
    """Summarize autonomous budgets and stop conditions as explicit artifacts."""
    evaluated_count = store.evaluated_count()
    pending_count = len(store.pending())
    promotion_permissions = {
        "allow_hidden_promotion_gates": automation_policy.allow_hidden_promotion_gates,
        "allow_pr_creation": automation_policy.allow_pr_creation,
        "allow_champion_status": automation_policy.allow_champion_status,
        "allow_human_decision_synthesis": automation_policy.allow_human_decision_synthesis,
    }
    return {
        "enabled": automation_policy.enabled,
        "automation_level": automation_policy.automation_level,
        "automation_budgets": {
            "candidate_budget": automation_policy.candidate_budget,
            "wall_clock_budget_sec": automation_policy.wall_clock_budget_sec,
            "gpu_hour_budget": automation_policy.gpu_hour_budget,
            "batch_size": automation_policy.batch_size,
            "planning_interval": automation_policy.planning_interval,
            "max_workers": max_workers,
        },
        "autonomous_budgets": {
            "max_candidates": automation_policy.candidate_budget,
            "max_workers": max_workers,
        },
        "stop_conditions": {
            "max_candidates_reached": evaluated_count >= automation_policy.candidate_budget,
            "target_nn_candidates_satisfied": (
                nn_study_progress.target_satisfied if nn_study_progress is not None else None
            ),
            "completed_nn_candidates": (
                nn_study_progress.completed_count if nn_study_progress is not None else None
            ),
            "target_nn_candidates": (
                nn_study_progress.target_nn_candidates if nn_study_progress is not None else None
            ),
            "pending_candidates": pending_count,
            "max_failure_rate": automation_policy.max_failure_rate,
            "max_repeated_failures": automation_policy.max_repeated_failures,
            "max_no_improvement_batches": automation_policy.max_no_improvement_batches,
            "controller_stop_reason": (
                search_controller_summary.get("stop_decision", {}).get("reason")
                if search_controller_summary is not None
                else None
            ),
            "controller_should_stop": (
                search_controller_summary.get("stop_decision", {}).get("should_stop")
                if search_controller_summary is not None
                else None
            ),
            "selector_stop_condition_status": (
                selector_decision.stop_condition_status
                if selector_decision is not None
                else "not_run"
            ),
        },
        "promotion_permissions": promotion_permissions,
        "search_controller": search_controller_summary,
        "nn_study_progress": (
            nn_study_progress.model_dump(mode="json") if nn_study_progress is not None else None
        ),
    }


def _candidate_planning_context_for(
    discovery_config: DiscoveryConfig,
    run_dir: Path,
    mutation_idx: int,
) -> CandidatePlanningContext:
    decision = load_latest_selector_decision(run_dir)
    if decision is None:
        return CandidatePlanningContext()

    combination_plan = load_latest_combination_plan(run_dir)
    selected_ids = list(decision.selected_idea_ids)
    selected_ideas = (
        IdeaCatalog(run_dir)
        .records_for_ids(
            selected_ids,
            max_items=max(1, len(selected_ids)),
            budget=discovery_config.context_budgets.get("idea_catalog"),
        )
        .ideas
    )
    ideas = {idea.idea_id: idea for idea in selected_ideas}
    idea_ids = tuple(decision.selected_idea_ids[:1])
    combination_plan_id: str | None = None
    ablation_arm_id: str | None = None
    if combination_plan is not None:
        arms = [
            arm
            for arm in combination_plan.ablation_plan.get("required_arms", [])
            if arm.get("idea_ids")
        ]
        if arms:
            arm = arms[mutation_idx % len(arms)]
            idea_ids = tuple(str(idea_id) for idea_id in arm.get("idea_ids", ()))
            combination_plan_id = combination_plan.combination_plan_id
            ablation_arm_id = str(arm.get("arm_id"))

    return CandidatePlanningContext(
        idea_ids=idea_ids,
        parent_candidate_ids=tuple(decision.selected_candidate_ids[:2]),
        selector_decision_id=decision.selector_decision_id,
        combination_plan_id=combination_plan_id,
        ablation_arm_id=ablation_arm_id,
        preferred_representation=_preferred_representation_for_ideas(
            discovery_config,
            idea_ids,
            ideas,
        ),
    )


def _preferred_representation_for_ideas(
    discovery_config: DiscoveryConfig,
    idea_ids: tuple[str, ...],
    ideas: dict[str, IdeaRecord],
) -> str | None:
    allowed = set(discovery_config.candidate.representations)
    for idea_id in idea_ids:
        idea = ideas.get(idea_id)
        if idea is not None and idea.novelty_diversity_tag in allowed:
            return idea.novelty_diversity_tag
    return None


def _planned_mutation_kind(
    *,
    base_mutation_kind: str,
    planning_context: CandidatePlanningContext,
) -> str:
    if planning_context.combination_plan_id is None:
        return base_mutation_kind
    if planning_context.ablation_arm_id == "combined":
        return "combination"
    if planning_context.ablation_arm_id is not None:
        return "ablation"
    return base_mutation_kind


def build_prompt_context(
    discovery_config: DiscoveryConfig,
    nodes: list[RunnerNode],
    selected: list[RunnerNode],
) -> dict[str, Any]:
    """Build candidate-visible prompt context without hidden promotion seeds."""
    visible_seed_bundles = []
    for split in discovery_config.seeds.candidate_visible_splits:
        bundle = load_seed_bundle(getattr(discovery_config.seeds, split))
        visible_seed_bundles.append(
            {
                "split": split,
                "name": bundle.name,
                "seed_count": len(bundle.seed_ids),
                "num_envs": bundle.num_envs,
                "episode_horizon": bundle.episode_horizon,
                "common_random_numbers": bundle.common_random_numbers,
            }
        )

    failure_counts = Counter(
        node.failure_category for node in nodes if node.failure_category is not None
    )
    gate_catalog = build_gate_catalog(discovery_config)
    visible_gate_plan = [
        gate for gate in gate_catalog["gates"] if bool(gate.get("candidate_visible"))
    ]
    withheld_gate_kinds = sorted(
        {
            str(gate["kind"])
            for gate in gate_catalog["gates"]
            if not bool(gate.get("candidate_visible"))
        }
    )
    context = {
        "schema_version": 1,
        "scenario": discovery_config.target.scenario,
        "primary_metric": discovery_config.target.primary_metric,
        "candidate_family": discovery_config.candidate.family,
        "representations": discovery_config.candidate.representations,
        "policy_search_representations": discovery_config.candidate.policy_search_representations,
        "implementation_mechanisms": discovery_config.candidate.implementation_mechanisms,
        "action_formats": discovery_config.candidate.action_formats,
        "action_shape": discovery_config.candidate.action_shape,
        "target_nn_candidates": discovery_config.workflow.target_nn_candidates,
        "mutation_scope": discovery_config.candidate.mutation_scope,
        "allowed_imports": discovery_config.candidate.allowed_imports,
        "visible_seed_bundles": visible_seed_bundles,
        "promotion_seed_policy": "promotion seed IDs and hidden stress scenarios are withheld",
        "evaluated_count": sum(1 for node in nodes if node.evaluated),
        "passed_count": sum(1 for node in nodes if node.status == "passed"),
        "failure_counts": dict(sorted(failure_counts.items())),
        "selected_candidates": [_prompt_candidate_summary(node) for node in selected],
        "ts1_readiness_limit": _ts1_readiness_limit(discovery_config),
        "gate_decision_plan": {
            "ts1_role": gate_catalog["ts1"]["role"],
            "ts2_role": gate_catalog["ts2"]["role"],
            "visible_gates": visible_gate_plan,
            "withheld_gate_kinds": withheld_gate_kinds,
            "manifest_name": "manifest.json",
        },
    }
    text = (
        f"Scenario {discovery_config.target.scenario}; optimize mean_total_cost; "
        f"action shape {discovery_config.candidate.action_shape}; "
        "policy-search representations "
        f"{', '.join(discovery_config.candidate.policy_search_representations)}. "
        "Use only candidate-local policy/config mutations. Promotion seed IDs and hidden "
        "stress scenarios are withheld."
    )
    context["summary_text"] = text
    _assert_prompt_context_hides_promotion_seeds(discovery_config, context)
    return context


def _node_from_plan(plan: CandidatePlan) -> RunnerNode:
    return RunnerNode(
        node_id=plan.node_id,
        sequence=plan.sequence,
        generation=plan.generation,
        candidate_ref=plan.candidate_ref,
        discovery_config_path=plan.discovery_config_path,
        source_kind=plan.source_kind,
        family=plan.family,
        representation=plan.representation,
        policy_search_representation=plan.policy_search_representation,
        action_format=plan.action_format,
        implementation_mechanism=plan.implementation_mechanism,
        mutation_kind=plan.mutation_kind,
        parent_ids=plan.parent_ids,
        diversity_key=plan.diversity_key,
        hypothesis=plan.hypothesis,
        idea_ids=list(plan.idea_ids),
        selector_decision_id=plan.selector_decision_id,
        combination_plan_id=plan.combination_plan_id,
        ablation_arm_id=plan.ablation_arm_id,
    )


def _node_with_result(
    node: RunnerNode,
    result: DiscoveryEvaluateResult,
    *,
    store_root: Path,
) -> RunnerNode:
    score = result.score
    metric = score.metrics.get(score.primary_metric)
    status: RunnerNodeStatus = "passed" if score.status == "passed" else "failed"
    expected_device = (
        result.candidate_record.expected_device or result.candidate_record.budgets.device
    )
    score_path = normalize_artifact_path_for_storage(
        store_root,
        result.score_path,
        kind="score",
        allow_directory=False,
    )
    record_path = normalize_artifact_path_for_storage(
        store_root,
        result.candidate_record_path,
        kind="candidate_record",
        allow_directory=False,
    )
    evaluation_run_dir = normalize_artifact_path_for_storage(
        store_root,
        result.run_dir,
        kind="evaluation_run_dir",
        allow_directory=True,
    )
    return node.model_copy(
        update={
            "status": status,
            "primary_metric": metric,
            "failure_category": score.failure_category,
            "failure_reason": score.failure_reason,
            "evaluator_candidate_id": score.candidate_id,
            "score_path": score_path,
            "candidate_record_path": record_path,
            "run_dir": evaluation_run_dir,
            "family": result.candidate_record.family,
            "representation": result.candidate_record.representation,
            "policy_search_representation": result.candidate_record.policy_search_representation,
            "action_format": result.candidate_record.action_format,
            "implementation_mechanism": result.candidate_record.implementation_mechanism,
            "prompt_summary": result.candidate_record.prompt_summary,
            "runtime_sec": score.runtime_sec,
            "peak_memory_bytes": score.peak_memory_bytes,
            "expected_device": expected_device,
            "idea_ids": result.candidate_record.idea_ids,
            "selector_decision_id": result.candidate_record.selector_decision_id,
            "combination_plan_id": result.candidate_record.combination_plan_id,
            "ablation_arm_id": result.candidate_record.ablation_arm_id,
        }
    )


def _run_local_evaluation_loop(
    *,
    discovery_config_path: Path,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    journal: DiscoveryJournal,
    max_candidates: int,
    search_controller: DeterministicSearchController,
    max_workers: int,
    selector: DiversitySelector,
    mutation_engine: CandidateMutationEngine,
    evaluate_fn: EvaluateCandidateFn,
    gate_execution_mode: GateExecutionMode,
    cascade: bool | None,
) -> str:
    if max_workers == 1:
        _run_serial_evaluation_loop(
            discovery_config_path=discovery_config_path,
            discovery_config=discovery_config,
            store=store,
            journal=journal,
            max_candidates=max_candidates,
            search_controller=search_controller,
            selector=selector,
            mutation_engine=mutation_engine,
            evaluate_fn=evaluate_fn,
            gate_execution_mode=gate_execution_mode,
            cascade=cascade,
        )
        return "serial"

    use_process_pool = evaluate_fn is run_discover_evaluate
    executor_type = "process" if use_process_pool else "thread"
    futures: dict[Future[DiscoveryEvaluateResult], tuple[RunnerNode, str | None]] = {}
    scheduled_ids: set[str] = set()
    if use_process_pool:
        pool_context = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
        )
    else:
        pool_context = ThreadPoolExecutor(max_workers=max_workers)
    with pool_context as pool:
        while True:
            stop_decision = search_controller.stop_decision(
                store,
                scheduled_count=len(futures),
            )
            if stop_decision.should_stop and not futures:
                search_controller.stop_decision(store, record=True)
                journal.append(
                    "search_controller_stopped",
                    stop_decision.model_dump(mode="json"),
                )
                break
            while (
                len(futures) < max_workers
                and not search_controller.stop_decision(
                    store,
                    scheduled_count=len(futures),
                ).should_stop
            ):
                batch_plan = search_controller.plan_batch(
                    store,
                    scheduled_count=len(futures),
                )
                journal.append(
                    "search_controller_batch_planned",
                    batch_plan.model_dump(mode="json"),
                )
                node = _next_node_for_evaluation(
                    discovery_config=discovery_config,
                    store=store,
                    journal=journal,
                    selector=selector,
                    mutation_engine=mutation_engine,
                    scheduled_ids=scheduled_ids,
                    search_controller=search_controller,
                    batch_plan=batch_plan,
                )
                scheduled_ids.add(node.node_id)
                candidate_gate_name = batch_plan.gate_decision.requested_gate
                node_config_path = _node_discovery_config_path(discovery_config_path, node)
                if use_process_pool:
                    future = pool.submit(
                        _evaluate_candidate_job,
                        node_config_path,
                        node.candidate_ref,
                        store.evaluation_dir(node),
                        candidate_gate_name,
                        batch_plan.gate_decision.gate_execution_mode,
                        cascade,
                    )
                else:
                    kwargs: dict[str, Any] = {
                        "candidate": node.candidate_ref,
                        "output": store.evaluation_dir(node),
                        "gate_name": candidate_gate_name,
                    }
                    if _callable_accepts_keyword(evaluate_fn, "cascade"):
                        kwargs["cascade"] = cascade
                    if _callable_accepts_keyword(evaluate_fn, "gate_execution_mode"):
                        kwargs["gate_execution_mode"] = batch_plan.gate_decision.gate_execution_mode
                    future = pool.submit(evaluate_fn, node_config_path, **kwargs)
                futures[future] = (node, candidate_gate_name)
                journal.append(
                    "candidate_evaluation_started",
                    {
                        "node_id": node.node_id,
                        "candidate_ref": node.candidate_ref,
                        "evaluation_dir": str(store.evaluation_dir(node)),
                        "gate_name": candidate_gate_name,
                        "gate_execution_mode": batch_plan.gate_decision.gate_execution_mode,
                        "search_batch_index": batch_plan.batch_index,
                    },
                )

            if not futures:
                break
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda item: futures[item][0].sequence):
                node, _candidate_gate_name = futures.pop(future)
                scheduled_ids.discard(node.node_id)
                try:
                    result = future.result()
                except Exception as exc:
                    _record_evaluation_exception(
                        store,
                        journal,
                        node,
                        exc,
                        discovery_config=discovery_config,
                    )
                else:
                    _record_evaluation_result(store, journal, node, result)
    return executor_type


def _run_serial_evaluation_loop(
    *,
    discovery_config_path: Path,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    journal: DiscoveryJournal,
    max_candidates: int,
    search_controller: DeterministicSearchController,
    selector: DiversitySelector,
    mutation_engine: CandidateMutationEngine,
    evaluate_fn: EvaluateCandidateFn,
    gate_execution_mode: GateExecutionMode,
    cascade: bool | None,
) -> None:
    del max_candidates
    scheduled_ids: set[str] = set()
    while True:
        stop_decision = search_controller.stop_decision(store)
        if stop_decision.should_stop:
            search_controller.stop_decision(store, record=True)
            journal.append(
                "search_controller_stopped",
                stop_decision.model_dump(mode="json"),
            )
            break
        batch_plan = search_controller.plan_batch(store)
        journal.append(
            "search_controller_batch_planned",
            batch_plan.model_dump(mode="json"),
        )
        node = _next_node_for_evaluation(
            discovery_config=discovery_config,
            store=store,
            journal=journal,
            selector=selector,
            mutation_engine=mutation_engine,
            scheduled_ids=scheduled_ids,
            search_controller=search_controller,
            batch_plan=batch_plan,
        )
        candidate_gate_name = batch_plan.gate_decision.requested_gate
        journal.append(
            "candidate_evaluation_started",
            {
                "node_id": node.node_id,
                "candidate_ref": node.candidate_ref,
                "evaluation_dir": str(store.evaluation_dir(node)),
                "gate_name": candidate_gate_name,
                "gate_execution_mode": batch_plan.gate_decision.gate_execution_mode,
                "search_batch_index": batch_plan.batch_index,
            },
        )
        try:
            node_config_path = _node_discovery_config_path(discovery_config_path, node)
            kwargs: dict[str, Any] = {
                "candidate": node.candidate_ref,
                "output": store.evaluation_dir(node),
                "gate_name": candidate_gate_name,
            }
            if _callable_accepts_keyword(evaluate_fn, "cascade"):
                kwargs["cascade"] = cascade
            if _callable_accepts_keyword(evaluate_fn, "gate_execution_mode"):
                kwargs["gate_execution_mode"] = batch_plan.gate_decision.gate_execution_mode
            result = evaluate_fn(node_config_path, **kwargs)
        except Exception as exc:
            _record_evaluation_exception(
                store,
                journal,
                node,
                exc,
                discovery_config=discovery_config,
            )
        else:
            _record_evaluation_result(store, journal, node, result)


def _evaluate_candidate_job(
    discovery_config_path: Path,
    candidate: str,
    output: Path,
    gate_name: str | None,
    gate_execution_mode: GateExecutionMode,
    cascade: bool | None,
) -> DiscoveryEvaluateResult:
    return run_discover_evaluate(
        discovery_config_path,
        candidate=candidate,
        output=output,
        gate_name=gate_name,
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
    )


def _node_discovery_config_path(default_path: Path, node: RunnerNode) -> Path:
    if node.discovery_config_path is None:
        return default_path
    return Path(node.discovery_config_path)


def _record_evaluation_result(
    store: CandidateStore,
    journal: DiscoveryJournal,
    node: RunnerNode,
    result: DiscoveryEvaluateResult,
) -> None:
    record_evaluation_result(store, journal, node, result)


def record_evaluation_result(
    store: CandidateStore,
    journal: DiscoveryJournal,
    node: RunnerNode,
    result: DiscoveryEvaluateResult,
) -> RunnerNode:
    """Persist an evaluator result into the runner candidate store.

    External first-class workflows use the same store normalization and journal
    event contract as the autonomous runner, so candidate evidence and
    experiment-tree readers do not need a parallel ingestion path.
    """
    result = _normalize_evaluation_artifact_refs(result)
    evaluated_node = _node_with_result(node, result, store_root=store.root)
    store.upsert(evaluated_node)
    journal.append(
        "candidate_evaluated",
        {
            "node_id": evaluated_node.node_id,
            "status": evaluated_node.status,
            "primary_metric": evaluated_node.primary_metric,
            "failure_category": evaluated_node.failure_category,
            "score_path": evaluated_node.score_path,
            "runtime_sec": evaluated_node.runtime_sec,
            "peak_memory_bytes": evaluated_node.peak_memory_bytes,
        },
    )
    return evaluated_node


def _record_evaluation_exception(
    store: CandidateStore,
    journal: DiscoveryJournal,
    node: RunnerNode,
    exc: BaseException,
    *,
    discovery_config: DiscoveryConfig,
) -> None:
    failure_reason = _redact_hidden_promotion_seed_text(
        f"{type(exc).__name__}: {exc}",
        discovery_config=discovery_config,
    )
    score_path, record_path = _write_runner_exception_artifacts(
        store=store,
        node=node,
        failure_reason=failure_reason,
        discovery_config=discovery_config,
    )
    score_path_ref = normalize_artifact_path_for_storage(
        store.root,
        score_path,
        kind="score",
        allow_directory=False,
    )
    record_path_ref = normalize_artifact_path_for_storage(
        store.root,
        record_path,
        kind="candidate_record",
        allow_directory=False,
    )
    evaluation_run_dir = normalize_artifact_path_for_storage(
        store.root,
        store.evaluation_dir(node),
        kind="evaluation_run_dir",
        allow_directory=True,
    )
    evaluated_node = node.model_copy(
        update={
            "status": "failed",
            "failure_category": "runner_evaluation_exception",
            "failure_reason": failure_reason,
            "runtime_sec": 0.0,
            "peak_memory_bytes": 0,
            "score_path": score_path_ref,
            "candidate_record_path": record_path_ref,
            "run_dir": evaluation_run_dir,
            "evaluator_candidate_id": node.node_id,
            "expected_device": _candidate_expected_device(discovery_config),
        }
    )
    store.upsert(evaluated_node)
    payload = {
        "node_id": evaluated_node.node_id,
        "status": evaluated_node.status,
        "primary_metric": evaluated_node.primary_metric,
        "failure_category": evaluated_node.failure_category,
        "failure_reason": evaluated_node.failure_reason,
        "score_path": evaluated_node.score_path,
        "runtime_sec": evaluated_node.runtime_sec,
        "peak_memory_bytes": evaluated_node.peak_memory_bytes,
    }
    journal.append("candidate_evaluation_exception", payload)
    journal.append("candidate_evaluated", payload)


def _normalize_evaluation_artifact_refs(
    result: DiscoveryEvaluateResult,
) -> DiscoveryEvaluateResult:
    artifacts = dict(result.score.artifacts)
    seed_bundle_ref = artifacts.get("seed_bundle")
    if seed_bundle_ref is None or _looks_like_artifact_path(str(seed_bundle_ref)):
        return result

    seed_bundle_path = result.run_dir / "seed_bundle_ref.json"
    seed_bundle_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed_split": result.score.seed_split,
                "seed_bundle_name": str(seed_bundle_ref),
                "seed_ids": "<withheld>",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    artifacts["seed_bundle"] = str(seed_bundle_path)
    score = result.score.model_copy(update={"artifacts": artifacts})
    result.score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    return DiscoveryEvaluateResult(
        score=score,
        candidate_record=result.candidate_record,
        run_dir=result.run_dir,
        score_path=result.score_path,
        candidate_record_path=result.candidate_record_path,
    )


def _write_runner_exception_artifacts(
    *,
    store: CandidateStore,
    node: RunnerNode,
    failure_reason: str,
    discovery_config: DiscoveryConfig,
) -> tuple[Path, Path]:
    evaluation_dir = store.evaluation_dir(node)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    score_path = evaluation_dir / "score.json"
    record_path = evaluation_dir / "candidate_record.json"
    artifacts = {
        "score": str(score_path),
        "candidate_record": str(record_path),
    }
    if _looks_like_artifact_path(node.candidate_ref):
        artifacts["candidate_source"] = node.candidate_ref
    score = DiscoveryScore(
        candidate_id=node.node_id,
        status="failed",
        metrics={},
        baseline_comparisons=[],
        seed_split="not_evaluated",
        scenario=discovery_config.target.scenario,
        failure_category="unreproducible_artifact",
        failure_reason=failure_reason,
        runtime_sec=0.0,
        peak_memory_bytes=0,
        artifacts=artifacts,
    )
    record = CandidateRecord(
        candidate_id=node.node_id,
        family=node.family,
        representation=node.representation,
        policy_search_representation=node.policy_search_representation,
        action_format=node.action_format,
        implementation_mechanism=node.implementation_mechanism,
        hypothesis=node.hypothesis,
        lineage=CandidateLineage(
            parent_ids=list(node.parent_ids),
            mutation_kind=node.mutation_kind,
            idea_ids=list(node.idea_ids),
            selector_decision_id=node.selector_decision_id,
            combination_plan_id=node.combination_plan_id,
            ablation_arm_id=node.ablation_arm_id,
        ),
        hashes=CandidateHashes(
            candidate_code=_hash_text_or_file(node.candidate_ref),
            candidate_config=_hash_json(
                {
                    "node_id": node.node_id,
                    "failure_category": "runner_evaluation_exception",
                    "failure_reason": failure_reason,
                }
            ),
            resolved_config=_hash_json(discovery_config.model_dump(mode="json")),
        ),
        mdp_declaration={},
        allowed_imports=list(discovery_config.candidate.allowed_imports),
        mutation_scope=list(discovery_config.candidate.mutation_scope),
        budgets=CandidateBudgets(**_candidate_budget_declaration(discovery_config)),
        expected_device=_candidate_expected_device(discovery_config),
        idea_ids=list(node.idea_ids),
        selector_decision_id=node.selector_decision_id,
        combination_plan_id=node.combination_plan_id,
        ablation_arm_id=node.ablation_arm_id,
        prompt_summary=(
            f"Runner-side evaluator exception for scenario "
            f"{discovery_config.target.scenario}; promotion seed IDs are withheld."
        ),
        artifact_paths={**artifacts, "run_dir": str(evaluation_dir)},
    )
    score_path.write_text(
        json.dumps(score.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    return score_path, record_path


def _hash_text_or_file(value: str) -> str:
    path = Path(value)
    if path.exists() and path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_json(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _looks_like_artifact_path(value: str) -> bool:
    if not value or ":" in value:
        return False
    path = Path(value)
    return path.is_absolute() or "/" in value or "\\" in value or path.suffix != ""


def _next_node_for_evaluation(
    *,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    journal: DiscoveryJournal,
    selector: DiversitySelector,
    mutation_engine: CandidateMutationEngine,
    scheduled_ids: set[str],
    search_controller: DeterministicSearchController,
    batch_plan: SearchBatchPlan,
) -> RunnerNode:
    pending = [node for node in store.pending() if node.node_id not in scheduled_ids]
    if pending:
        node = search_controller.select_pending_candidate(
            pending,
            store=store,
            batch_index=batch_plan.batch_index,
            gate_decision=batch_plan.gate_decision,
        )
        journal.append(
            "search_controller_candidate_selected",
            search_controller.candidate_decisions[-1].model_dump(mode="json"),
        )
        return node

    sequence = store.next_sequence()
    handoff_plan = _next_accepted_agent_candidate_handoff_plan(
        discovery_config=discovery_config,
        store=store,
        sequence=sequence,
    )
    if handoff_plan is not None:
        node = _node_from_plan(handoff_plan)
        store.upsert(node)
        search_controller.record_candidate_decision(
            node=node,
            batch_index=batch_plan.batch_index,
            acquisition_score=10.0,
            reason="accepted_agent_candidate_implementation_handoff",
            gate_decision=batch_plan.gate_decision,
            pending_candidate=False,
            operator_plan=None,
        )
        journal.append(
            "candidate_handoff_selected",
            {
                "node_id": node.node_id,
                "candidate_ref": node.candidate_ref,
                "representation": node.representation,
                "policy_search_representation": node.policy_search_representation,
                "implementation_mechanism": node.implementation_mechanism,
                "action_format": node.action_format,
                "mutation_kind": node.mutation_kind,
                "idea_ids": node.idea_ids,
                "selector_decision_id": node.selector_decision_id,
                "combination_plan_id": node.combination_plan_id,
                "ablation_arm_id": node.ablation_arm_id,
            },
        )
        journal.append(
            "search_controller_candidate_selected",
            search_controller.candidate_decisions[-1].model_dump(mode="json"),
        )
        return node
    trainable_plan = _next_trainable_checkpoint_handoff_plan(
        discovery_config=discovery_config,
        store=store,
        sequence=sequence,
    )
    if trainable_plan is not None:
        node = _node_from_plan(trainable_plan)
        store.upsert(node)
        search_controller.record_candidate_decision(
            node=node,
            batch_index=batch_plan.batch_index,
            acquisition_score=9.5,
            reason="trainable_checkpoint_workflow_handoff",
            gate_decision=batch_plan.gate_decision,
            pending_candidate=False,
            operator_plan=None,
        )
        journal.append(
            "candidate_handoff_selected",
            {
                "node_id": node.node_id,
                "candidate_ref": node.candidate_ref,
                "discovery_config_path": node.discovery_config_path,
                "representation": node.representation,
                "policy_search_representation": node.policy_search_representation,
                "implementation_mechanism": node.implementation_mechanism,
                "action_format": node.action_format,
                "mutation_kind": node.mutation_kind,
                "idea_ids": node.idea_ids,
                "selector_decision_id": node.selector_decision_id,
                "combination_plan_id": node.combination_plan_id,
                "ablation_arm_id": node.ablation_arm_id,
            },
        )
        journal.append(
            "search_controller_candidate_selected",
            search_controller.candidate_decisions[-1].model_dump(mode="json"),
        )
        return node
    promotion_node = _next_promotion_gate_reevaluation_node(
        store=store,
        selector=selector,
        scheduled_ids=scheduled_ids,
        search_controller=search_controller,
        batch_plan=batch_plan,
    )
    if promotion_node is not None:
        journal.append(
            "candidate_gate_reevaluation_selected",
            {
                "node_id": promotion_node.node_id,
                "candidate_ref": promotion_node.candidate_ref,
                "discovery_config_path": promotion_node.discovery_config_path,
                "gate_name": batch_plan.gate_decision.requested_gate,
                "gate_execution_mode": batch_plan.gate_decision.gate_execution_mode,
                "previous_score_path": promotion_node.score_path,
            },
        )
        journal.append(
            "search_controller_candidate_selected",
            search_controller.candidate_decisions[-1].model_dump(mode="json"),
        )
        return promotion_node
    controller_plan = search_controller.operator_plan(sequence=sequence, store=store)
    plan = _make_candidate_with_controller_plan(
        mutation_engine,
        sequence=sequence,
        discovery_config=discovery_config,
        store=store,
        selector=selector,
        controller_plan=controller_plan,
    )
    node = _node_from_plan(plan)
    store.upsert(node)
    search_controller.record_candidate_decision(
        node=node,
        batch_index=batch_plan.batch_index,
        acquisition_score=controller_plan.acquisition_score,
        reason=controller_plan.reason,
        gate_decision=batch_plan.gate_decision,
        pending_candidate=False,
        operator_plan=controller_plan,
    )
    journal.append(
        "candidate_generated",
        {
            "node_id": node.node_id,
            "candidate_ref": node.candidate_ref,
            "representation": node.representation,
            "policy_search_representation": node.policy_search_representation,
            "implementation_mechanism": node.implementation_mechanism,
            "action_format": node.action_format,
            "mutation_kind": node.mutation_kind,
            "parent_ids": node.parent_ids,
            "search_controller_plan": controller_plan.model_dump(mode="json"),
        },
    )
    journal.append(
        "search_controller_candidate_selected",
        search_controller.candidate_decisions[-1].model_dump(mode="json"),
    )
    return node


def _next_accepted_agent_candidate_handoff_plan(
    *,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    sequence: int,
) -> CandidatePlan | None:
    consumed = {
        Path(node.candidate_ref).resolve()
        for node in store.nodes
        if not node.candidate_ref.startswith("builtin:")
    }
    for handoff_path in sorted((store.root / "implementation").glob("implement_*.json")):
        try:
            handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not _handoff_is_accepted_agent_candidate(handoff):
            continue
        candidate_path = Path(str(handoff.get("candidate_path", "")))
        if not candidate_path.exists() or candidate_path.resolve() in consumed:
            continue
        metadata = _candidate_metadata_from_source(candidate_path)
        if not _metadata_is_evaluable_agent_candidate(metadata):
            continue
        if metadata.get("implementation_mechanism") not in (
            discovery_config.candidate.implementation_mechanisms
        ):
            continue
        representation = str(metadata.get("representation", "direct_policy"))
        policy_representation = str(metadata.get("policy_search_representation", representation))
        if policy_representation not in discovery_config.candidate.policy_search_representations:
            continue
        lineage = metadata.get("lineage") if isinstance(metadata.get("lineage"), dict) else {}
        mutation_kind = str(lineage.get("mutation_kind") or "llm_edit")
        node_id = _node_id(sequence, policy_representation, mutation_kind)
        return CandidatePlan(
            node_id=node_id,
            sequence=sequence,
            generation=1,
            candidate_ref=str(candidate_path),
            source_kind="agent_candidate",
            family=str(metadata.get("family", discovery_config.candidate.family)),
            representation=representation,
            policy_search_representation=policy_representation,
            action_format=str(metadata.get("action_format", "simulator_action")),
            implementation_mechanism=str(metadata.get("implementation_mechanism")),
            mutation_kind=mutation_kind,
            parent_ids=[
                str(parent) for parent in lineage.get("parent_ids", []) if isinstance(parent, str)
            ],
            diversity_key=policy_representation,
            hypothesis=str(metadata.get("hypothesis", "accepted agent candidate handoff")),
            idea_ids=tuple(
                str(idea_id) for idea_id in metadata.get("idea_ids", []) if isinstance(idea_id, str)
            ),
            selector_decision_id=_optional_str(metadata.get("selector_decision_id")),
            combination_plan_id=_optional_str(metadata.get("combination_plan_id")),
            ablation_arm_id=_optional_str(metadata.get("ablation_arm_id")),
        )
    return None


def _next_trainable_checkpoint_handoff_plan(
    *,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    sequence: int,
) -> CandidatePlan | None:
    if not discovery_config.trainable.enabled:
        return None
    consumed = {
        Path(node.candidate_ref).resolve()
        for node in store.nodes
        if not node.candidate_ref.startswith("builtin:")
    }
    for workflow_path in sorted((store.root / "trainable_checkpoints").glob("*/workflow.json")):
        try:
            workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if workflow.get("workflow") != "trainable_checkpoint":
            continue
        if workflow.get("ranking_eligible") is not True:
            continue
        raw_candidate_path = workflow.get("checkpoint_candidate_path") or workflow.get(
            "candidate_path"
        )
        if not isinstance(raw_candidate_path, str) or not raw_candidate_path.strip():
            continue
        candidate_path = Path(raw_candidate_path)
        if not candidate_path.exists() or candidate_path.resolve() in consumed:
            continue
        metadata = _candidate_metadata_from_source(candidate_path)
        if metadata.get("family") != "trainable_policy":
            continue
        if metadata.get("implementation_mechanism") not in {
            "trainable_module",
            "trained_checkpoint",
        }:
            continue
        representation = str(metadata.get("representation", "centralized_mlp"))
        policy_representation = str(metadata.get("policy_search_representation", representation))
        if policy_representation not in discovery_config.candidate.policy_search_representations:
            continue
        config_path = workflow.get("trainable_discovery_config_path")
        if not isinstance(config_path, str) or not Path(config_path).exists():
            continue
        raw_node_id = workflow.get("candidate_node_id")
        node_id = (
            str(raw_node_id)
            if isinstance(raw_node_id, str)
            and raw_node_id.strip()
            and store.get(str(raw_node_id)) is None
            else _node_id(sequence, policy_representation, "trainable_checkpoint")
        )
        lineage = metadata.get("lineage") if isinstance(metadata.get("lineage"), dict) else {}
        mutation_kind = str(
            metadata.get("workflow_stage") or workflow.get("stage") or "trainable_checkpoint"
        )
        return CandidatePlan(
            node_id=node_id,
            sequence=sequence,
            generation=1,
            candidate_ref=str(candidate_path),
            source_kind="trainable",
            family="trainable_policy",
            representation=representation,
            policy_search_representation=policy_representation,
            action_format=str(metadata.get("action_format", "raw_representation")),
            implementation_mechanism=str(metadata.get("implementation_mechanism")),
            mutation_kind=mutation_kind,
            parent_ids=[
                str(parent) for parent in lineage.get("parent_ids", []) if isinstance(parent, str)
            ],
            diversity_key=f"trainable_policy:{policy_representation}:{workflow.get('stage')}",
            hypothesis=str(metadata.get("hypothesis", "trainable checkpoint workflow handoff")),
            discovery_config_path=str(config_path),
            idea_ids=tuple(
                str(idea_id) for idea_id in metadata.get("idea_ids", []) if isinstance(idea_id, str)
            ),
            selector_decision_id=_optional_str(metadata.get("selector_decision_id")),
            combination_plan_id=_optional_str(metadata.get("combination_plan_id")),
            ablation_arm_id=_optional_str(metadata.get("ablation_arm_id")),
        )
    return None


def _handoff_is_accepted_agent_candidate(handoff: dict[str, Any]) -> bool:
    candidate_harness = handoff.get("candidate_harness")
    review = handoff.get("review")
    if not isinstance(candidate_harness, dict) or not isinstance(review, dict):
        return False
    if candidate_harness.get("status") != "succeeded" or review.get("status") != "accepted":
        return False
    for key in ("manifest_path", "run_record_path", "output_summary_path"):
        if not _handoff_artifact_path(candidate_harness.get(key)).exists():
            return False
    return _handoff_artifact_path(review.get("review_path")).exists()


def _handoff_artifact_path(value: Any) -> Path:
    return Path(str(value)) if isinstance(value, str) and value.strip() else Path("__missing__")


def _metadata_is_evaluable_agent_candidate(metadata: dict[str, Any]) -> bool:
    provenance = metadata.get("implementation_provenance")
    return (
        metadata.get("implementation_mechanism") == "agent_candidate"
        and isinstance(provenance, dict)
        and provenance.get("review_status") == "accepted"
        and bool(provenance.get("task_packet_hash"))
        and bool(provenance.get("prompt_hash"))
        and bool(provenance.get("source_diff_hash"))
        and bool(provenance.get("output_summary_hash"))
    )


def _candidate_metadata_from_source(candidate_path: Path) -> dict[str, Any]:
    try:
        tree = ast.parse(candidate_path.read_text(encoding="utf-8"))
    except SyntaxError:
        return {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
            for target in node.targets
        ):
            continue
        try:
            value = ast.literal_eval(node.value)
        except Exception:
            return {}
        return value if isinstance(value, dict) else {}
    return {}


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _next_promotion_gate_reevaluation_node(
    *,
    store: CandidateStore,
    selector: DiversitySelector,
    scheduled_ids: set[str],
    search_controller: DeterministicSearchController,
    batch_plan: SearchBatchPlan,
) -> RunnerNode | None:
    if batch_plan.gate_decision.requested_gate is None:
        return None
    if (
        _gate_seed_split_for_name(
            search_controller.discovery_config,
            batch_plan.gate_decision.requested_gate,
        )
        != "promotion"
    ):
        return None
    candidates = _promotion_gate_reevaluation_candidates(
        store.nodes,
        scheduled_ids=scheduled_ids,
        ignore_existing_promotion_evidence=search_controller.ignore_existing_promotion_evidence,
    )
    if not candidates:
        return None
    selected = selector.select(candidates, limit=1)
    node = selected[0] if selected else sorted(candidates, key=_node_rank_key)[0]
    search_controller.record_candidate_decision(
        node=node,
        batch_index=batch_plan.batch_index,
        acquisition_score=9.0,
        reason="explicit_promotion_gate_reevaluation",
        gate_decision=batch_plan.gate_decision,
        pending_candidate=False,
        operator_plan=None,
    )
    return node


def _promotion_gate_reevaluation_candidates(
    nodes: list[RunnerNode],
    *,
    scheduled_ids: set[str],
    ignore_existing_promotion_evidence: bool = False,
) -> list[RunnerNode]:
    return [
        node
        for node in nodes
        if node.node_id not in scheduled_ids
        and node.status == "passed"
        and (ignore_existing_promotion_evidence or _node_score_seed_split(node) != "promotion")
    ]


def _gate_seed_split_for_name(discovery_config: DiscoveryConfig, gate_name: str) -> str | None:
    for gate in discovery_config.gates:
        if gate.name == gate_name or gate.kind == gate_name:
            return gate.seed_split
    return None


def _node_score_seed_split(node: RunnerNode) -> str | None:
    if node.score_path is None:
        return None
    path = Path(node.score_path)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    seed_split = raw.get("seed_split")
    return seed_split if isinstance(seed_split, str) else None


def build_nn_study_progress(
    discovery_config: DiscoveryConfig,
    nodes: list[RunnerNode],
    *,
    run_dir: Path,
) -> NNStudyProgress:
    """Classify persisted artifacts against the configured artifact-backed TS1 NN contract."""
    target = discovery_config.workflow.target_nn_candidates
    candidates = [
        _nn_candidate_artifact_evidence(node, run_dir=run_dir)
        for node in sorted(nodes, key=lambda item: item.sequence)
    ]
    completed = [candidate for candidate in candidates if candidate.counts_toward_target]
    failed_attempts = [
        candidate for candidate in candidates if candidate.count_status == "attempted_failed"
    ]
    non_counting = [
        candidate
        for candidate in candidates
        if not candidate.counts_toward_target and candidate.count_status != "attempted_failed"
    ]
    completed_count = len(completed)
    return NNStudyProgress(
        target_nn_candidates=target,
        completed_count=completed_count,
        attempted_count=completed_count + len(failed_attempts),
        failed_attempt_count=len(failed_attempts),
        remaining_count=max(0, target - completed_count),
        target_satisfied=completed_count >= target,
        completed_node_ids=[candidate.node_id for candidate in completed],
        attempted_failed_node_ids=[candidate.node_id for candidate in failed_attempts],
        non_counting_node_ids=[candidate.node_id for candidate in non_counting],
        candidates=candidates,
    )


def nn_study_progress_artifact_contract() -> dict[str, str]:
    """Public probe for the configured-NN progress artifact contract."""

    return {
        "model": "NNStudyProgress",
        "target_field": "target_nn_candidates",
        "completed_field": "completed_count",
        "target_satisfied_field": "target_satisfied",
        "target_satisfied_rule": "completed_count >= target_nn_candidates",
        "candidate_completed_status": "completed",
    }


def _nn_candidate_artifact_evidence(
    node: RunnerNode,
    *,
    run_dir: Path,
) -> NNCandidateArtifactEvidence:
    score_path = _runner_artifact_path(run_dir, node.score_path)
    record_path = _runner_artifact_path(run_dir, node.candidate_record_path)
    if not node.evaluated:
        return _nn_artifact_evidence(
            node,
            count_status="non_counting",
            reason="candidate_not_evaluated",
            score_path=score_path,
            record_path=record_path,
        )
    if (
        score_path is None
        or record_path is None
        or not score_path.exists()
        or not record_path.exists()
    ):
        return _nn_artifact_evidence(
            node,
            count_status="artifact_missing",
            reason="score_or_candidate_record_artifact_missing",
            score_path=score_path,
            record_path=record_path,
        )
    try:
        score = DiscoveryScore.model_validate(json.loads(score_path.read_text(encoding="utf-8")))
        record = CandidateRecord.model_validate(json.loads(record_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _nn_artifact_evidence(
            node,
            count_status="artifact_invalid",
            reason=f"score_or_candidate_record_artifact_invalid: {type(exc).__name__}",
            score_path=score_path,
            record_path=record_path,
        )

    baseline_ids = [comparison.baseline_id for comparison in score.baseline_comparisons]
    has_trivial = any(_is_trivial_baseline_id(baseline_id) for baseline_id in baseline_ids)
    has_configured = any(not _is_trivial_baseline_id(baseline_id) for baseline_id in baseline_ids)
    terminal_ts1 = _score_is_ts1_ranking_terminal(score)
    training_artifacts = _training_artifact_paths(record, run_dir=run_dir)
    training_attempted = _training_attempted(record, score)
    metadata_matches = (
        node.family == record.family
        and node.representation == record.representation
        and node.policy_search_representation == record.policy_search_representation
        and node.action_format == record.action_format
        and node.implementation_mechanism == record.implementation_mechanism
    )
    neural_representation = (
        node.policy_search_representation in _NN_POLICY_SEARCH_REPRESENTATIONS
        and record.policy_search_representation in _NN_POLICY_SEARCH_REPRESENTATIONS
    )
    nn_mechanism = (
        node.implementation_mechanism in _NN_IMPLEMENTATION_MECHANISMS
        and record.implementation_mechanism in _NN_IMPLEMENTATION_MECHANISMS
    )
    real_nn_source = node.source_kind in _NN_SOURCE_KINDS
    training_complete = _training_artifacts_complete(record, run_dir=run_dir)
    agent_candidate_complete = _agent_candidate_provenance_artifacts_complete(
        record,
        run_dir=run_dir,
    )
    counts_toward_target = (
        node.status == "passed"
        and score.status == "passed"
        and real_nn_source
        and neural_representation
        and nn_mechanism
        and metadata_matches
        and terminal_ts1
        and has_configured
        and has_trivial
        and training_complete
        and agent_candidate_complete
    )
    if counts_toward_target:
        return _nn_artifact_evidence(
            node,
            count_status="completed",
            reason="completed_ts1_neural_candidate_artifacts_present",
            score=score,
            record=record,
            score_path=score_path,
            record_path=record_path,
            baseline_ids=baseline_ids,
            has_configured=has_configured,
            has_trivial=has_trivial,
            terminal_ts1=terminal_ts1,
            training_artifacts=training_artifacts,
            attempted=True,
        )
    if (
        node.status == "failed"
        and score.status == "failed"
        and neural_representation
        and nn_mechanism
        and training_attempted
    ):
        return _nn_artifact_evidence(
            node,
            count_status="attempted_failed",
            reason="neural_training_attempt_failed_with_typed_score_metadata",
            score=score,
            record=record,
            score_path=score_path,
            record_path=record_path,
            baseline_ids=baseline_ids,
            has_configured=has_configured,
            has_trivial=has_trivial,
            terminal_ts1=terminal_ts1,
            training_artifacts=training_artifacts,
            attempted=True,
        )

    reason = _nn_non_counting_reason(
        node=node,
        score=score,
        record=record,
        real_nn_source=real_nn_source,
        neural_representation=neural_representation,
        nn_mechanism=nn_mechanism,
        metadata_matches=metadata_matches,
        terminal_ts1=terminal_ts1,
        has_configured=has_configured,
        has_trivial=has_trivial,
        training_complete=training_complete,
        agent_candidate_complete=agent_candidate_complete,
    )
    return _nn_artifact_evidence(
        node,
        count_status="non_counting",
        reason=reason,
        score=score,
        record=record,
        score_path=score_path,
        record_path=record_path,
        baseline_ids=baseline_ids,
        has_configured=has_configured,
        has_trivial=has_trivial,
        terminal_ts1=terminal_ts1,
        training_artifacts=training_artifacts,
        attempted=False,
    )


def _nn_artifact_evidence(
    node: RunnerNode,
    *,
    count_status: NNCandidateCountStatus,
    reason: str,
    score_path: Path | None,
    record_path: Path | None,
    score: DiscoveryScore | None = None,
    record: CandidateRecord | None = None,
    baseline_ids: list[str] | None = None,
    has_configured: bool = False,
    has_trivial: bool = False,
    terminal_ts1: bool = False,
    training_artifacts: dict[str, str] | None = None,
    attempted: bool = False,
) -> NNCandidateArtifactEvidence:
    counts_toward_target = count_status == "completed"
    return NNCandidateArtifactEvidence(
        node_id=node.node_id,
        candidate_id=score.candidate_id if score is not None else node.evaluator_candidate_id,
        count_status=count_status,
        counts_toward_target=counts_toward_target,
        attempted_candidate=attempted,
        terminal_ts1_outcome=terminal_ts1,
        reason=reason,
        source_kind=node.source_kind,
        family=record.family if record is not None else node.family,
        representation=record.representation if record is not None else node.representation,
        policy_search_representation=(
            record.policy_search_representation
            if record is not None
            else node.policy_search_representation
        ),
        action_format=record.action_format if record is not None else node.action_format,
        implementation_mechanism=(
            record.implementation_mechanism if record is not None else node.implementation_mechanism
        ),
        runner_status=node.status,
        score_status=score.status if score is not None else None,
        seed_split=score.seed_split if score is not None else None,
        scenario=score.scenario if score is not None else None,
        score_path=str(score_path) if score_path is not None else node.score_path,
        candidate_record_path=(
            str(record_path) if record_path is not None else node.candidate_record_path
        ),
        checkpoint_hash=record.checkpoint_hash if record is not None else None,
        training_artifact_paths=training_artifacts or {},
        baseline_comparison_ids=baseline_ids or [],
        has_configured_baseline_comparison=has_configured,
        has_trivial_policy_comparison=has_trivial,
        failure_category=(score.failure_category if score is not None else node.failure_category),
        failure_reason=score.failure_reason if score is not None else node.failure_reason,
        diagnostics=_nn_progress_diagnostics(
            node=node,
            count_status=count_status,
            reason=reason,
            score_path=score_path,
            record_path=record_path,
        ),
    )


def _nn_progress_diagnostics(
    *,
    node: RunnerNode,
    count_status: NNCandidateCountStatus,
    reason: str,
    score_path: Path | None,
    record_path: Path | None,
) -> list[ContractDiagnostic]:
    if count_status == "completed":
        return []
    if count_status == "artifact_missing":
        missing_field = (
            "candidate_store[].score_path"
            if score_path is None or not score_path.exists()
            else "candidate_store[].candidate_record_path"
        )
        path = score_path if score_path is not None and not score_path.exists() else record_path
        return [
            contract_diagnostic(
                code="NN_PROGRESS_ARTIFACT_MISSING",
                severity="error",
                classification_impact="blocked_artifact_contract",
                missing_or_invalid_field=missing_field,
                producer="discover-evaluate TS1 artifacts",
                consumer="discover-run NNStudyProgress and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract="src/inventory_lab/discovery/runner.py NNStudyProgress",
                path_or_command=str(path or "candidate_store.json"),
                redacted_remediation_hint=(
                    "Regenerate or restore the missing TS1 score and candidate record artifacts."
                ),
            )
        ]
    if count_status == "artifact_invalid":
        return [
            contract_diagnostic(
                code="NN_PROGRESS_ARTIFACT_INVALID",
                severity="error",
                classification_impact="blocked_artifact_contract",
                missing_or_invalid_field="DiscoveryScore or CandidateRecord",
                producer="discover-evaluate TS1 artifacts",
                consumer="discover-run NNStudyProgress and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract="src/inventory_lab/discovery/runner.py NNStudyProgress",
                path_or_command=str(score_path or record_path or "candidate_store.json"),
                redacted_remediation_hint=(
                    "Repair the invalid score or candidate record JSON before counting NN progress."
                ),
            )
        ]
    if reason in {
        "runner_node_and_candidate_record_metadata_do_not_match",
        "score_is_not_terminal_ts1_ranking_evidence",
        "score_missing_configured_or_trivial_baseline_comparison",
        "trainable_candidate_missing_ranking_training_checkpoint_artifacts",
        "agent_candidate_missing_accepted_implementation_provenance",
    }:
        return [
            contract_diagnostic(
                code=f"NN_PROGRESS_{reason.upper()}",
                severity="error",
                classification_impact="blocked_artifact_contract",
                missing_or_invalid_field=_nn_progress_missing_field(reason),
                producer="candidate_store.json, DiscoveryScore, and CandidateRecord artifacts",
                consumer="discover-run NNStudyProgress and discover-final-report",
                owner="configured-NN progress artifact contract",
                owning_contract="src/inventory_lab/discovery/runner.py NNStudyProgress",
                path_or_command=str(score_path or record_path or "candidate_store.json"),
                redacted_remediation_hint=_nn_progress_hint(reason),
            )
        ]
    return [
        contract_diagnostic(
            code=f"NN_PROGRESS_{reason.upper()}",
            severity="info",
            classification_impact="none",
            missing_or_invalid_field="NNStudyProgress.candidates[].count_status",
            producer="candidate_store.json",
            consumer="discover-run NNStudyProgress",
            owner="configured-NN progress candidate eligibility",
            owning_contract="src/inventory_lab/discovery/runner.py NNStudyProgress",
            path_or_command=str(score_path or record_path or "candidate_store.json"),
            redacted_remediation_hint=(
                "Candidate does not count toward the configured-NN artifact target; this is not "
                "a producer/consumer contract defect by itself."
            ),
        )
    ]


def _nn_progress_missing_field(reason: str) -> str:
    fields = {
        "runner_node_and_candidate_record_metadata_do_not_match": (
            "candidate_store/candidate_record metadata parity"
        ),
        "score_is_not_terminal_ts1_ranking_evidence": "DiscoveryScore.gates.ts1_search_ranking",
        "score_missing_configured_or_trivial_baseline_comparison": (
            "DiscoveryScore.baseline_comparisons"
        ),
        "trainable_candidate_missing_ranking_training_checkpoint_artifacts": (
            "CandidateRecord.training_artifacts"
        ),
        "agent_candidate_missing_accepted_implementation_provenance": (
            "CandidateRecord.implementation_provenance.candidate_harness_*"
        ),
    }
    return fields.get(reason, "NNStudyProgress.candidates[]")


def _nn_progress_hint(reason: str) -> str:
    hints = {
        "runner_node_and_candidate_record_metadata_do_not_match": (
            "Regenerate candidate_store and candidate_record from the same accepted candidate."
        ),
        "score_is_not_terminal_ts1_ranking_evidence": (
            "Regenerate a terminal TS1 ranking score before counting NN progress."
        ),
        "score_missing_configured_or_trivial_baseline_comparison": (
            "Regenerate TS1 scoring with configured and trivial baseline comparisons."
        ),
        "trainable_candidate_missing_ranking_training_checkpoint_artifacts": (
            "Restore training config, checkpoint, hashes, and ranking eligibility evidence."
        ),
        "agent_candidate_missing_accepted_implementation_provenance": (
            "Restore accepted agent-candidate candidate harness provenance and artifacts."
        ),
    }
    return hints.get(reason, "Repair the artifact contract before counting NN progress.")


def _runner_artifact_path(run_dir: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else run_dir / path


def _score_is_ts1_ranking_terminal(score: DiscoveryScore) -> bool:
    if score.scenario != _TS1_SCENARIO:
        return False
    for gate in score.gates:
        gate_kind = str(gate.details.get("kind") or gate.name)
        if gate.name in _TS1_RANKING_GATE_KINDS or gate_kind in _TS1_RANKING_GATE_KINDS:
            return gate.status in {"passed", "failed"}
    return False


def _training_attempted(record: CandidateRecord, score: DiscoveryScore) -> bool:
    artifacts = {**record.artifact_paths, **score.artifacts}
    return bool(
        "training_failure" in artifacts
        or record.training_config_snapshot
        or record.training_config_hash
        or record.training_evidence_tier
    )


def _training_artifacts_complete(record: CandidateRecord, *, run_dir: Path) -> bool:
    if record.implementation_mechanism not in _TRAINED_NN_IMPLEMENTATION_MECHANISMS:
        return True
    required_values = (
        record.training_config_snapshot,
        record.training_config_hash,
        record.training_evidence_tier,
        record.checkpoint_path,
        record.checkpoint_hash,
    )
    if any(value in {None, ""} for value in required_values):
        return False
    if record.training_ranking_eligible is not True:
        return False
    for path_value in (
        record.training_config_snapshot,
        record.checkpoint_path,
        record.artifact_paths.get("training_stage"),
        record.artifact_paths.get("training_curve"),
    ):
        path = _runner_artifact_path(run_dir, path_value)
        if path is None or not path.exists():
            return False
    checkpoint_path = _runner_artifact_path(run_dir, record.checkpoint_path)
    return checkpoint_path is not None and record.checkpoint_hash == _hash_text_or_file(
        str(checkpoint_path)
    )


def _agent_candidate_provenance_artifacts_complete(
    record: CandidateRecord,
    *,
    run_dir: Path,
) -> bool:
    if record.implementation_mechanism != "agent_candidate":
        return True
    provenance = record.implementation_provenance
    if provenance is None or provenance.review_status != "accepted":
        return False
    required_text = (
        provenance.task_packet_hash,
        provenance.prompt_hash,
        provenance.source_diff_hash,
        provenance.output_summary_hash,
        provenance.accepted_rejected_reason,
    )
    if any(value in {None, ""} for value in required_text):
        return False
    required_paths = (
        provenance.candidate_harness_manifest_path,
        provenance.candidate_harness_run_record_path,
        provenance.candidate_workspace_output_summary_path,
        provenance.review_record_path,
    )
    resolved_paths = [_runner_artifact_path(run_dir, value) for value in required_paths]
    if any(path is None or not path.is_file() for path in resolved_paths):
        return False
    output_summary_path = _runner_artifact_path(
        run_dir,
        provenance.candidate_workspace_output_summary_path,
    )
    return output_summary_path is not None and provenance.output_summary_hash == _hash_text_or_file(
        str(output_summary_path)
    )


def _training_artifact_paths(record: CandidateRecord, *, run_dir: Path) -> dict[str, str]:
    keys = (
        "training_config_snapshot",
        "training_curve",
        "training_stage",
        "training_failure",
        "checkpoint_path",
        "checkpoint_dir",
    )
    paths: dict[str, str] = {}
    if record.training_config_snapshot:
        paths["training_config_snapshot"] = str(
            _runner_artifact_path(run_dir, record.training_config_snapshot)
        )
    if record.checkpoint_path:
        paths["checkpoint_path"] = str(_runner_artifact_path(run_dir, record.checkpoint_path))
    for key in keys:
        value = record.artifact_paths.get(key)
        if value:
            paths[key] = str(_runner_artifact_path(run_dir, value))
    return paths


def _nn_non_counting_reason(
    *,
    node: RunnerNode,
    score: DiscoveryScore,
    record: CandidateRecord,
    real_nn_source: bool,
    neural_representation: bool,
    nn_mechanism: bool,
    metadata_matches: bool,
    terminal_ts1: bool,
    has_configured: bool,
    has_trivial: bool,
    training_complete: bool,
    agent_candidate_complete: bool,
) -> str:
    if node.source_kind in {"builtin", "template", "mutation"}:
        return "smoke_builtin_or_runner_generated_candidate"
    if not real_nn_source:
        return "candidate_source_kind_is_not_neural_handoff"
    if not neural_representation:
        return "policy_search_representation_is_not_neural"
    if not nn_mechanism:
        return "implementation_mechanism_is_not_neural_candidate"
    if not metadata_matches:
        return "runner_node_and_candidate_record_metadata_do_not_match"
    if score.status != "passed" or node.status != "passed":
        return "candidate_did_not_pass_completed_ts1_score"
    if not terminal_ts1:
        return "score_is_not_terminal_ts1_ranking_evidence"
    if not has_configured or not has_trivial:
        return "score_missing_configured_or_trivial_baseline_comparison"
    if not training_complete:
        return "trainable_candidate_missing_ranking_training_checkpoint_artifacts"
    if not agent_candidate_complete:
        return "agent_candidate_missing_accepted_implementation_provenance"
    if record.family not in {"direct_policy", "trainable_policy"}:
        return "candidate_family_is_not_policy_candidate"
    return "does_not_satisfy_completed_nn_candidate_contract"


def _is_trivial_baseline_id(baseline_id: str) -> bool:
    normalized = baseline_id.lower()
    return "trivial" in normalized or "no_order" in normalized or "no-order" in normalized


def _make_candidate_with_controller_plan(
    mutation_engine: CandidateMutationEngine,
    *,
    sequence: int,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    selector: DiversitySelector,
    controller_plan: SearchOperatorPlan,
) -> CandidatePlan:
    make_candidate = mutation_engine.make_candidate
    if _callable_accepts_keyword(make_candidate, "controller_plan"):
        return make_candidate(
            sequence=sequence,
            discovery_config=discovery_config,
            store=store,
            selector=selector,
            controller_plan=controller_plan,
        )
    return make_candidate(
        sequence=sequence,
        discovery_config=discovery_config,
        store=store,
        selector=selector,
    )


def _callable_accepts_keyword(fn: Callable[..., Any], keyword: str) -> bool:
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    return keyword in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _build_throughput_summary(
    *,
    discovery_config: DiscoveryConfig,
    nodes: list[RunnerNode],
    selected: list[RunnerNode],
    max_candidates: int,
    automation_policy: DiscoveryAutomationConfig,
    existing_evaluated: int,
    max_workers: int,
    executor_type: str,
    runtime_sec: float,
    gpu_visibility: dict[str, Any],
    search_controller_summary: dict[str, Any] | None = None,
    nn_study_progress: NNStudyProgress | None = None,
) -> dict[str, Any]:
    evaluated = [node for node in nodes if node.evaluated]
    passed = [node for node in evaluated if node.status == "passed"]
    failed = [node for node in evaluated if node.status == "failed"]
    failure_counts = Counter(node.failure_category or "unknown" for node in failed)
    diversity_counts = Counter(node.diversity_key for node in evaluated)
    runtime_values = [node.runtime_sec for node in evaluated if node.runtime_sec is not None]
    memory_values = [
        node.peak_memory_bytes for node in evaluated if node.peak_memory_bytes is not None
    ]
    gpu_runtime_sec = sum(
        node.runtime_sec or 0.0 for node in evaluated if _is_cuda_device(node.expected_device)
    )
    evaluated_this_run = max(0, len(evaluated) - existing_evaluated)
    candidates_per_hour = evaluated_this_run / (runtime_sec / 3600.0) if runtime_sec > 0 else None
    gpu_hours_per_valid_candidate = (gpu_runtime_sec / 3600.0) / len(passed) if passed else None
    return {
        "schema_version": 1,
        "scenario": discovery_config.target.scenario,
        "primary_metric": discovery_config.target.primary_metric,
        "execution": {
            "mode": "local",
            "max_workers": max_workers,
            "executor_type": executor_type,
            "distributed_scheduler": None,
            "distributed_gpu_visibility_required": True,
        },
        "max_candidates": max_candidates,
        "automation_policy": automation_policy.model_dump(mode="json"),
        "existing_evaluated": existing_evaluated,
        "evaluated_count": len(evaluated),
        "evaluated_this_run": evaluated_this_run,
        "passed_count": len(passed),
        "failed_count": len(failed),
        "nn_study_progress": (
            nn_study_progress.model_dump(mode="json") if nn_study_progress is not None else None
        ),
        "valid_rate": _rate(len(passed), len(evaluated)),
        "timeout_rate": _rate(failure_counts.get("timeout", 0), len(evaluated)),
        "failure_categories": dict(sorted(failure_counts.items())),
        "diversity": {
            "unique_keys": len(diversity_counts),
            "by_key": dict(sorted(diversity_counts.items())),
            "selected_node_ids": [node.node_id for node in selected],
        },
        "candidates_per_hour": candidates_per_hour,
        "gpu_runtime_sec_total": gpu_runtime_sec,
        "gpu_hours_per_valid_candidate": gpu_hours_per_valid_candidate,
        "runtime": {
            "wall_clock_sec": runtime_sec,
            "candidate_runtime_sec_total": sum(runtime_values),
            "candidate_runtime_sec_mean": _mean(runtime_values),
            "candidate_runtime_sec_max": max(runtime_values) if runtime_values else None,
        },
        "memory": {
            "peak_memory_bytes_max": max(memory_values) if memory_values else None,
            "peak_memory_bytes_mean": _mean(memory_values),
        },
        "gpu_visibility": gpu_visibility,
        "search_controller": search_controller_summary,
    }


def _gpu_visibility_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {"checked_with": "torch.cuda"}
    try:
        available = torch.cuda.is_available()
        count = torch.cuda.device_count()
        metadata.update(
            {
                "cuda_available": available,
                "device_count": count,
                "devices": [
                    {"index": idx, "name": torch.cuda.get_device_name(idx)} for idx in range(count)
                ],
            }
        )
    except Exception as exc:  # pragma: no cover - defensive hardware probe path
        metadata.update(
            {
                "cuda_available": False,
                "device_count": 0,
                "devices": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    return metadata


def _is_cuda_device(device: str | None) -> bool:
    return device is not None and device.startswith("cuda")


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _mean(values: list[float] | list[int]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _gpu_hours_used(nodes: list[RunnerNode]) -> float:
    return (
        sum(
            node.runtime_sec or 0.0
            for node in nodes
            if node.evaluated and _is_cuda_device(node.expected_device)
        )
        / 3600.0
    )


def _failure_rate(nodes: list[RunnerNode]) -> float | None:
    evaluated = [node for node in nodes if node.evaluated]
    if not evaluated:
        return None
    failed = sum(1 for node in evaluated if node.status == "failed")
    return failed / len(evaluated)


def _consecutive_failures(nodes: list[RunnerNode]) -> int:
    count = 0
    evaluated = [candidate for candidate in nodes if candidate.evaluated]
    for node in sorted(evaluated, key=lambda candidate: candidate.sequence, reverse=True):
        if node.status != "failed":
            break
        count += 1
    return count


def _no_improvement_batches(nodes: list[RunnerNode], *, batch_size: int) -> int:
    evaluated = sorted([node for node in nodes if node.evaluated], key=lambda node: node.sequence)
    best_so_far = float("inf")
    no_improvement = 0
    for start_idx in range(0, len(evaluated), batch_size):
        batch = evaluated[start_idx : start_idx + batch_size]
        metrics = [
            node.primary_metric
            for node in batch
            if node.status == "passed" and node.primary_metric is not None
        ]
        if not metrics:
            continue
        batch_best = min(metrics)
        if batch_best < best_so_far:
            best_so_far = batch_best
            no_improvement = 0
        else:
            no_improvement += 1
    return no_improvement


def _latest_unrepaired_failure(nodes: list[RunnerNode]) -> RunnerNode | None:
    failed = sorted(
        [node for node in nodes if node.status == "failed"],
        key=lambda node: node.sequence,
    )
    for node in reversed(failed):
        repaired = any(
            candidate.sequence > node.sequence
            and candidate.mutation_kind == "repair"
            and node.node_id in candidate.parent_ids
            for candidate in nodes
        )
        if not repaired:
            return node
    return None


def _bootstrap_operator_plan(sequence: int) -> SearchOperatorPlan | None:
    if sequence < len(_BUILTIN_SEEDS):
        _, representation, _ = _BUILTIN_SEEDS[sequence]
        return SearchOperatorPlan(
            sequence=sequence,
            mutation_kind="seed",
            representation=representation,
            acquisition_score=10.0,
            reason="builtin_seed_bootstrap",
            evidence={"bootstrap_source": "builtin_seed"},
        )

    template_idx = sequence - len(_BUILTIN_SEEDS)
    if template_idx < len(_POLICY_TEMPLATE_REPRESENTATIONS):
        representation = _POLICY_TEMPLATE_REPRESENTATIONS[template_idx]
        return SearchOperatorPlan(
            sequence=sequence,
            mutation_kind="seed",
            representation=representation,
            acquisition_score=9.0,
            reason="policy_template_bootstrap",
            evidence={"bootstrap_source": "policy_template"},
        )
    return None


def _gate_kind_for_name(discovery_config: DiscoveryConfig, gate_name: str) -> str:
    for gate in discovery_config.gates:
        if gate.name == gate_name or gate.kind == gate_name:
            return gate.kind or gate.name
    return gate_name


def _allowed_or_default_representation(representation: str, allowed: list[str]) -> str:
    if representation in allowed:
        return representation
    if allowed:
        return allowed[0]
    return representation


def _runner_smoke_template_representations(discovery_config: DiscoveryConfig) -> list[str]:
    """Concrete smoke representations the deterministic renderer may emit."""
    candidates = (
        discovery_config.candidate.policy_search_representations
        or discovery_config.candidate.representations
    )
    return [
        representation
        for representation in candidates
        if representation in SMOKE_ONLY_REPRESENTATIONS
    ]


def _node_rank_key(node: RunnerNode) -> tuple[int, float, int]:
    status_rank = 0 if node.status == "passed" else 1
    metric = node.primary_metric if node.primary_metric is not None else float("inf")
    return (status_rank, metric, node.sequence)


def _node_id(sequence: int, representation: str, mutation_kind: str) -> str:
    slug = f"{representation}_{mutation_kind}".replace("-", "_").replace(":", "_")
    digest = hashlib.sha256(f"{sequence}:{slug}".encode()).hexdigest()[:8]
    return f"cand_{sequence:04d}_{slug}_{digest}"


def _mutation_hypothesis(
    mutation_kind: str,
    representation: str,
    *,
    planning_context: CandidatePlanningContext | None = None,
) -> str:
    if planning_context is not None and planning_context.has_planning_lineage:
        idea_text = ", ".join(planning_context.idea_ids) or "selected ideas"
        if planning_context.combination_plan_id is not None:
            return (
                f"{mutation_kind.title()} arm {planning_context.ablation_arm_id} for "
                f"{representation}, derived from {idea_text} under selector decision "
                f"{planning_context.selector_decision_id}."
            )
        return (
            f"Selector-guided {mutation_kind} for {representation}, derived from "
            f"{idea_text} under selector decision {planning_context.selector_decision_id}."
        )
    if mutation_kind == "llm_edit":
        return (
            f"Deterministic local stand-in for an LLM edit of a {representation} candidate; "
            "external model calls remain outside the simulator and are disabled in this MVP."
        )
    if mutation_kind == "repair":
        return f"Repair mutation for a promising {representation} failure."
    if mutation_kind == "config_search":
        return f"Candidate-local config search over {representation} action scale."
    if mutation_kind == "template_mutation":
        return f"Template mutation for the {representation} policy family."
    return f"Parameter mutation for the {representation} policy family."


def _candidate_mdp_declaration() -> dict[str, Any]:
    return {
        "state_variables": {"reads": ["observation"], "changes": []},
        "decision_variables": {
            "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
            "changes": [],
        },
        "exogenous_information": {"reads": [], "changes": []},
        "transition_function": {"reads": "simulator outputs only", "changes": []},
        "objective_function": {
            "training_proxy": None,
            "final_metric": "mean_total_cost",
            "changes": [],
        },
    }


def _candidate_expected_device(discovery_config: DiscoveryConfig) -> str:
    budget = candidate_execution_budget(discovery_config)
    if budget.device is None:
        raise ValueError(
            "candidate execution budget must resolve a literal device before "
            "runner candidates can be rendered"
        )
    return budget.device


def _candidate_budget_declaration(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    budget = candidate_execution_budget(discovery_config)
    return {
        "timeout_sec": budget.timeout_sec,
        "memory_bytes": budget.memory_bytes,
        "device": budget.device,
    }


def _render_candidate_source(*, metadata: dict[str, Any], action_value: float) -> str:
    return f"""import torch

CANDIDATE_METADATA = {metadata!r}
_ACTION_VALUE = {action_value!r}


class CandidatePolicy:
    family = CANDIDATE_METADATA["family"]

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return torch.full(
            (observation.shape[0], context.action_dim),
            _ACTION_VALUE,
            dtype=torch.float32,
            device=observation.device,
        )
"""


def _prompt_candidate_summary(node: RunnerNode) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "status": node.status,
        "representation": node.representation,
        "policy_search_representation": node.policy_search_representation,
        "implementation_mechanism": node.implementation_mechanism,
        "action_format": node.action_format,
        "mutation_kind": node.mutation_kind,
        "primary_metric": node.primary_metric,
        "failure_category": node.failure_category,
        "parent_ids": node.parent_ids,
    }


def _ts1_readiness_limit(discovery_config: DiscoveryConfig) -> str | None:
    if discovery_config.target.scenario != "test_structure_1":
        return None
    readiness = discovery_config.ts1_readiness
    if (
        readiness.claim_mode == "representation_ranking"
        and readiness.baseline_calibration_ready
        and readiness.observation_feature_ready
        and readiness.candidate_visible_state_ready
        and readiness.validation_tests_passed
    ):
        return None
    return (
        "Discovery TS1 results are interface and artifact conformance checks only until "
        "the TS1 (s, S) baseline calibration and candidate-visible pipeline observation "
        "readiness items are closed or explicitly accepted by human review."
    )


def _assert_prompt_context_hides_promotion_seeds(
    discovery_config: DiscoveryConfig,
    prompt_context: dict[str, Any],
) -> None:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    leaked = find_seed_id_leaks(prompt_context, promotion.seed_ids)
    if leaked:
        raise ValueError(f"prompt context leaked hidden promotion seed IDs: {leaked}")


def _write_run_summary(
    summary_path: Path,
    summary_payload: dict[str, Any],
    *,
    discovery_config: DiscoveryConfig,
) -> None:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    leaked = find_seed_id_leaks(summary_payload, promotion.seed_ids)
    if leaked:
        raise ValueError(f"run_summary.json would leak hidden promotion seed IDs: {leaked}")
    _write_json(summary_path, summary_payload)


def _required_artifact_section(summary_payload: dict[str, Any], current_key: str) -> dict[str, Any]:
    """Return a semantic artifact section from the current runner summary contract."""
    value = summary_payload.get(current_key)
    if not isinstance(value, dict):
        raise ValueError(f"run summary is missing required artifact section {current_key!r}")
    return value


def _write_runner_manifest(
    *,
    manifest_path: Path,
    discovery_config_path: Path,
    discovery_config: DiscoveryConfig,
    run_dir: Path,
    summary_payload: dict[str, Any],
    nodes: list[RunnerNode],
    selected: list[RunnerNode],
    prompt_context: dict[str, Any],
    artifact_paths: dict[str, str],
) -> Path:
    evaluated = [node for node in nodes if node.evaluated]
    failed = [node for node in evaluated if node.status == "failed"]
    candidate_records = []
    for node in nodes:
        candidate_records.append(
            {
                "node_id": node.node_id,
                "sequence": node.sequence,
                "status": node.status,
                "candidate_ref": node.candidate_ref,
                "source_kind": node.source_kind,
                "family": node.family,
                "representation": node.representation,
                "policy_search_representation": node.policy_search_representation,
                "action_format": node.action_format,
                "implementation_mechanism": node.implementation_mechanism,
                "mutation_kind": node.mutation_kind,
                "parent_ids": node.parent_ids,
                "idea_ids": node.idea_ids,
                "selector_decision_id": node.selector_decision_id,
                "combination_plan_id": node.combination_plan_id,
                "ablation_arm_id": node.ablation_arm_id,
                "evaluator_candidate_id": node.evaluator_candidate_id,
                "primary_metric": node.primary_metric,
                "failure_category": node.failure_category,
                "failure_reason": node.failure_reason,
                "runtime_sec": node.runtime_sec,
                "peak_memory_bytes": node.peak_memory_bytes,
                "expected_device": node.expected_device,
                "score_path": node.score_path,
                "candidate_record_path": node.candidate_record_path,
                "run_dir": node.run_dir,
            }
        )
    planning_artifacts = _required_artifact_section(summary_payload, "planning_artifacts")
    task_packet_artifacts = _required_artifact_section(summary_payload, "task_packet_artifacts")
    analysis_artifacts = _required_artifact_section(summary_payload, "analysis_artifacts")
    payload = {
        "schema_version": 1,
        "artifact_type": "discovery_runner_manifest",
        "scope": "discover-run",
        "discovery_config": str(discovery_config_path),
        "run_dir": str(run_dir),
        "target": {
            "scenario": discovery_config.target.scenario,
            "experiment": str(discovery_config.target.experiment),
            "primary_metric": discovery_config.target.primary_metric,
            "candidate_action_shape": discovery_config.candidate.action_shape,
        },
        "gate_catalog": build_gate_catalog(discovery_config),
        "seeds": seed_split_summaries(discovery_config),
        "automation_policy": summary_payload.get("automation_policy"),
        "automation_controls": summary_payload.get("automation_controls"),
        "nn_study_progress": summary_payload.get("nn_study_progress"),
        "summary": {
            "evaluated_count": len(evaluated),
            "passed_count": sum(1 for node in evaluated if node.status == "passed"),
            "failed_count": len(failed),
            "completed_nn_candidates": summary_payload.get("nn_study_progress", {}).get(
                "completed_count"
            ),
            "target_nn_candidates": summary_payload.get("nn_study_progress", {}).get(
                "target_nn_candidates"
            ),
            "selected_node_ids": [node.node_id for node in selected],
            "runtime_sec": summary_payload.get("runtime_sec"),
            "throughput": summary_payload.get("throughput"),
        },
        "hardware": {
            "gpu_visibility": summary_payload.get("throughput", {}).get("gpu_visibility"),
            "candidate_expected_devices": sorted(
                {node.expected_device for node in evaluated if node.expected_device is not None}
            ),
        },
        "metrics": {
            "selected_candidates": [
                {
                    "node_id": node.node_id,
                    "primary_metric": node.primary_metric,
                    "score_path": node.score_path,
                }
                for node in selected
            ],
            "failure_categories": dict(
                sorted(Counter(node.failure_category or "unknown" for node in failed).items())
            ),
        },
        "failures": [
            {
                "node_id": node.node_id,
                "category": node.failure_category,
                "reason": node.failure_reason,
                "score_path": node.score_path,
            }
            for node in failed
        ],
        "candidates": candidate_records,
        "prompt_context": prompt_context,
        "prompts_traces_reports": {
            "idea_paths": planning_artifacts.get("idea_paths", []),
            "selector_decision_path": planning_artifacts.get("selector_decision_path"),
            "combination_plan_path": planning_artifacts.get("combination_plan_path"),
            "candidate_evidence_pack_path": planning_artifacts.get("candidate_evidence_pack_path"),
            "context_pack_path": planning_artifacts.get("context_pack_path"),
            "context_pack_artifact_id": planning_artifacts.get("context_pack_artifact_id"),
            "context_pack_id": planning_artifacts.get("context_pack_id"),
            "context_pack_hash": planning_artifacts.get("context_pack_hash"),
            "task_packet_path": task_packet_artifacts.get("task_packet_path"),
            "prompt_path": task_packet_artifacts.get("prompt_path"),
            "prompt_metadata_path": task_packet_artifacts.get("prompt_metadata_path"),
            "analysis_summary_path": analysis_artifacts.get("analysis_summary_path"),
            "analysis_report_paths": analysis_artifacts.get("analysis_report_paths", []),
            "analysis_evidence_pack_path": analysis_artifacts.get("analysis_evidence_pack_path"),
            "analysis_evidence_pack_artifact_id": analysis_artifacts.get(
                "analysis_evidence_pack_artifact_id"
            ),
            "analysis_evidence_pack_id": analysis_artifacts.get("analysis_evidence_pack_id"),
            "analysis_evidence_pack_hash": analysis_artifacts.get("analysis_evidence_pack_hash"),
        },
        "artifacts": artifact_paths,
        "rerun": {
            "start_argv": [
                "uv",
                "run",
                "inventory-lab",
                "discover-run",
                str(discovery_config_path),
                "--output",
                str(run_dir),
            ],
            "resume_argv": [
                "uv",
                "run",
                "inventory-lab",
                "discover-run",
                str(discovery_config_path),
                "--output",
                str(run_dir),
                "--resume",
            ],
            "requires_repo_checkout": True,
        },
        "validation_commands": [
            "uv run python -m pytest tests/performance/test_ts1_structure.py "
            "tests/performance/test_ts2_structure.py tests/performance/test_rollout.py",
            'uv run python -m pytest -m "not gpu and not slow"',
            "uv run python -m ruff check src/ tests/",
        ],
        "governance_contract": {
            "simulator_semantics_changed": False,
            "primary_metric_preserved": discovery_config.target.primary_metric == "mean_total_cost",
            "hidden_promotion_seed_ids_visible": False,
            "ts1_first_ranking_target": True,
            "ts2_finalist_stress_gate": any(
                (gate.kind or gate.name) == TS2_PASS_THROUGH_GATE_KIND
                for gate in discovery_config.gates
            ),
            "promotion_permissions_fail_closed": all(
                not bool(getattr(discovery_config.automation, field))
                for field in (
                    "allow_hidden_promotion_gates",
                    "allow_pr_creation",
                    "allow_champion_status",
                    "allow_human_decision_synthesis",
                )
            ),
            "target_nn_candidate_count_artifact_backed": True,
            "multi_node_candidate_training_requires_explicit_approval": True,
        },
        "manifest_hash": "pending",
    }
    payload["manifest_hash"] = stable_repro_hash(
        {key: value for key, value in payload.items() if key != "manifest_hash"}
    )
    _assert_runner_artifact_hides_promotion_seeds(
        discovery_config,
        payload,
        artifact_name=manifest_path.name,
    )
    _write_json(manifest_path, payload)
    return manifest_path


def _write_search_controller_artifact(
    path: Path,
    payload: dict[str, Any],
    *,
    discovery_config: DiscoveryConfig,
) -> None:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    leaked = find_seed_id_leaks(payload, promotion.seed_ids)
    if leaked:
        raise ValueError(f"search_controller.json would leak hidden promotion seed IDs: {leaked}")
    _write_json(path, payload)


def _assert_runner_artifact_hides_promotion_seeds(
    discovery_config: DiscoveryConfig,
    payload: dict[str, Any],
    *,
    artifact_name: str,
) -> None:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    leaked = find_seed_id_leaks(payload, promotion.seed_ids)
    if leaked:
        raise ValueError(f"{artifact_name} would leak hidden promotion seed IDs: {leaked}")


def _redact_hidden_promotion_seed_text(
    text: str,
    *,
    discovery_config: DiscoveryConfig,
) -> str:
    promotion = load_seed_bundle(discovery_config.seeds.promotion)
    redacted = text
    for seed_id in promotion.seed_ids:
        redacted = redacted.replace(str(seed_id), "<hidden_promotion_seed>")
    return redacted


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "CandidateMutationEngine",
    "CandidatePlan",
    "CandidateStore",
    "DeterministicSearchController",
    "DiscoveryJournal",
    "DiscoveryRunnerResult",
    "DiversitySelector",
    "NNCandidateArtifactEvidence",
    "NNStudyProgress",
    "PlanningArtifactBundle",
    "RunnerNode",
    "SearchBatchPlan",
    "SearchCandidateDecision",
    "SearchGateDecision",
    "SearchOperatorPlan",
    "SearchStopDecision",
    "StubMutationEngine",
    "build_experiment_tree_from_runner",
    "build_nn_study_progress",
    "build_prompt_context",
    "nn_study_progress_artifact_contract",
    "record_evaluation_result",
    "record_ts2_pass_through_experiment_tree",
    "run_discovery_runner",
    "run_ts2_pass_through",
]
