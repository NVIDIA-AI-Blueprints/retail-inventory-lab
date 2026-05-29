"""Evidence-backed selector decisions for discovery planning."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .artifacts import DiscoveryArtifactStore
from .evaluator import load_discovery_config, load_seed_bundle
from .experiment_tree import ExperimentTreeNode, ExperimentTreeStore
from .models import (
    AnalysisReport,
    CandidateRecord,
    CandidateStatus,
    ContractDiagnostic,
    DiscoveryScore,
    IdeaRecord,
    PromotionFinding,
    SelectorDecision,
    SolutionDatabaseRecord,
    TS2PassThroughArtifactRef,
    TS2PassThroughExclusionReason,
    TS2PassThroughResolution,
    TS2PassThroughResolvedCandidate,
    contract_diagnostic,
)
from .seed_visibility import find_seed_id_leaks
from .solution_db import load_solution_database

_CHAMPION_STATUSES = {"champion", "human_accepted", "promotion_candidate"}
_NEAR_MISS_STATUSES = {"valid_but_worse", "search_win", "validation_win", "stress_win"}
_INTERESTING_FAILURE_STATUSES = {"interesting_failure"}
_RISK_PENALTY = {"low": 0.0, "medium": 0.15, "high": 0.35}
_PROMOTION_STAGE_NODE_TYPES = {"replication", "aggregation"}
_TRIVIAL_BASELINE_MARKERS = ("trivial", "no_order", "no-order")
_TS1_SCENARIO = "test_structure_1"
_TS1_RANKING_GATE_KINDS = frozenset({"ts1_search_ranking", "ts1_validation_ranking"})
_NN_POLICY_SEARCH_REPRESENTATIONS = frozenset(
    {"centralized_mlp", "decentralized_mlp", "gnn_policy"}
)
_NN_IMPLEMENTATION_MECHANISMS = frozenset(
    {"agent_candidate", "trainable_module", "trained_checkpoint"}
)
_TRAINED_NN_IMPLEMENTATION_MECHANISMS = frozenset({"trainable_module", "trained_checkpoint"})
_NN_SOURCE_KINDS = frozenset({"agent_candidate", "trainable"})
_TS2_CONTRACT_EXCLUSION_REASONS = frozenset(
    {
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
        "non_ts1_terminal_score",
        "agent_candidate_provenance_missing",
        "ts2_gate_not_configured",
        "ts2_gate_target_mismatch",
        "evaluation_exception",
    }
)
_KPI_METRIC_KEYS = {
    "fill_rate",
    "service_level",
    "lost_sales",
    "stockout_events",
    "inventory_turns",
    "working_capital",
    "var_95",
    "cvar_95",
}


class SelectorCandidateEvidence(BaseModel):
    """Candidate evidence visible to the selector."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    candidate_id: str
    candidate_status: CandidateStatus | str
    family: str
    representation: str
    hypothesis: str
    primary_metric: float | None = None
    baseline_delta: float | None = None
    pareto_vector: dict[str, float] = Field(default_factory=dict)
    diversity_niche: str | None = None
    failure_category: str | None = None
    idea_ids: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def required_text_is_not_empty(self) -> SelectorCandidateEvidence:
        for value in (
            self.candidate_id,
            self.candidate_status,
            self.family,
            self.representation,
            self.hypothesis,
        ):
            if not str(value).strip():
                raise ValueError("candidate evidence text fields must not be empty")
        return self


class PromotionEligibilityArtifactRef(BaseModel):
    """Run-relative artifact reference used by promotion eligibility selection."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    path: str
    hash: str | None = None
    hash_basis: str = "persisted_bytes"
    node_ids: list[str] = Field(default_factory=list)
    record_ids: list[str] = Field(default_factory=list)


class PromotionCandidateRejectionReason(BaseModel):
    """One fail-closed reason for rejecting a candidate from promotion selection."""

    model_config = ConfigDict(extra="forbid")

    category: str
    message: str
    artifact_refs: list[str] = Field(default_factory=list)


class PromotionCandidateEligibility(BaseModel):
    """Eligibility assessment for one candidate-store entry."""

    model_config = ConfigDict(extra="forbid")

    candidate_node_id: str
    eligible: bool
    explanation: list[str] = Field(default_factory=list)
    rejection_reasons: list[PromotionCandidateRejectionReason] = Field(default_factory=list)
    artifact_refs: list[PromotionEligibilityArtifactRef] = Field(default_factory=list)
    primary_metric: float | None = None
    gate_execution_status: str | None = None
    promotion_criteria_status: str


class PromotionEligibilitySelection(BaseModel):
    """Promotion-reviewed candidate selector output."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    eligibility: str = "promotion-reviewed"
    selected_candidate_id: str
    explanation: list[str]
    selected_candidate_artifacts: list[PromotionEligibilityArtifactRef]
    rejected_candidates: list[PromotionCandidateEligibility] = Field(default_factory=list)


class FinalistCandidateSelection(BaseModel):
    """Artifact-backed TS2 finalist selection from candidate-store evidence."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    eligibility: str = "ts2-finalist"
    selected_candidate_id: str
    selected_candidate_ref: str
    explanation: list[str]
    rejected_candidate_ids: list[str] = Field(default_factory=list)


class PromotionEligibilitySelectionError(ValueError):
    """Raised when promotion candidate selection must fail closed."""

    def __init__(
        self,
        message: str,
        *,
        candidates: Sequence[PromotionCandidateEligibility],
    ) -> None:
        self.candidates = tuple(candidates)
        super().__init__(message)


class _PromotionSelectorCandidateNode(BaseModel):
    """Typed subset of a candidate-store runner node used by the selector."""

    model_config = ConfigDict(extra="allow")

    node_id: str
    status: str
    candidate_ref: str | None = None
    source_kind: str | None = None
    family: str | None = None
    representation: str | None = None
    policy_search_representation: str | None = None
    action_format: str | None = None
    implementation_mechanism: str | None = None
    score_path: str | None = None
    candidate_record_path: str | None = None
    primary_metric: float | None = None


class EvidenceBackedSelector:
    """Build non-greedy selector decisions from ideas and candidate evidence."""

    def __init__(
        self,
        *,
        exploration_weight: float = 0.4,
        exploitation_weight: float = 0.6,
        idea_budget: int = 4,
        candidate_budget: int = 4,
        near_miss_tolerance: float = 0.10,
    ) -> None:
        if exploration_weight < 0 or exploitation_weight < 0:
            raise ValueError("selector weights must be non-negative")
        if exploration_weight == 0 and exploitation_weight == 0:
            raise ValueError("at least one selector weight must be positive")
        if idea_budget <= 0 or candidate_budget <= 0:
            raise ValueError("selector budgets must be positive")
        if near_miss_tolerance < 0:
            raise ValueError("near_miss_tolerance must be non-negative")
        self.exploration_weight = exploration_weight
        self.exploitation_weight = exploitation_weight
        self.idea_budget = idea_budget
        self.candidate_budget = candidate_budget
        self.near_miss_tolerance = near_miss_tolerance

    def select(
        self,
        *,
        ideas: Sequence[IdeaRecord],
        candidates: Sequence[SelectorCandidateEvidence] = (),
        input_artifact_ids: Sequence[str],
        user_preferences: Mapping[str, Any] | None = None,
        combination_plan_id: str | None = None,
        ablation_plan: Mapping[str, Any] | None = None,
        created_at: str | None = None,
    ) -> SelectorDecision:
        """Return a selector decision with transparent evidence context."""
        if not input_artifact_ids:
            raise ValueError("input_artifact_ids must not be empty")
        preferences = dict(user_preferences or {})
        selected_ideas = self._select_ideas(ideas, preferences)
        pareto_candidates = _pareto_frontier(candidates)
        champion_ids = [
            candidate.candidate_id
            for candidate in candidates
            if candidate.candidate_status in _CHAMPION_STATUSES
        ]
        near_misses = self._near_miss_context(candidates)
        interesting_failures = [
            candidate
            for candidate in candidates
            if candidate.candidate_status in _INTERESTING_FAILURE_STATUSES
            or candidate.failure_category is not None
        ]
        selected_candidate_ids = self._select_candidates(
            champion_ids=champion_ids,
            pareto_candidates=pareto_candidates,
            candidates=candidates,
        )
        created = created_at or datetime.now(UTC).isoformat()
        pool_hash = _stable_hash(
            {
                "ideas": [idea.model_dump(mode="json") for idea in ideas],
                "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
                "user_preferences": preferences,
            }
        )
        payload: dict[str, Any] = {
            "selector_decision_id": f"selector_{pool_hash[:12]}",
            "created_at": created,
            "input_artifact_ids": list(input_artifact_ids),
            "candidate_pool_snapshot_id": f"pool_{pool_hash[:12]}",
            "exploration_weight": self.exploration_weight,
            "exploitation_weight": self.exploitation_weight,
            "selected_idea_ids": [idea.idea_id for idea in selected_ideas],
            "selected_candidate_ids": selected_candidate_ids,
            "rationale": self._rationale(
                selected_ideas=selected_ideas,
                selected_candidate_ids=selected_candidate_ids,
                pareto_candidates=pareto_candidates,
                near_misses=near_misses,
                interesting_failures=interesting_failures,
            ),
            "diversity_coverage": _diversity_coverage(selected_ideas, candidates),
            "pareto_context": {
                "candidate_ids": [candidate.candidate_id for candidate in pareto_candidates],
                "basis": (
                    "nondominated lower-is-better pareto_vector values; primary_metric fallback"
                ),
            },
            "near_miss_context": {
                "candidate_ids": [candidate.candidate_id for candidate in near_misses],
                "tolerance": self.near_miss_tolerance,
            },
            "interesting_failure_context": {
                "candidate_ids": [candidate.candidate_id for candidate in interesting_failures],
                "failure_categories": dict(
                    sorted(
                        Counter(
                            candidate.failure_category
                            for candidate in interesting_failures
                            if candidate.failure_category is not None
                        ).items()
                    )
                ),
            },
            "user_preferences": preferences,
            "next_actions": _next_actions(selected_ideas, combination_plan_id),
            "input_pool_hash": pool_hash,
            "decision_hash": "pending",
            "rejected_alternatives": [
                idea.idea_id
                for idea in ideas
                if idea.idea_id not in {selected.idea_id for selected in selected_ideas}
            ],
            "combination_plan_id": combination_plan_id,
            "ablation_plan": dict(ablation_plan) if ablation_plan is not None else None,
            "stop_condition_status": (
                "continue" if selected_ideas or selected_candidate_ids else "blocked"
            ),
        }
        payload["decision_hash"] = _stable_hash(payload)
        return SelectorDecision.model_validate(payload)

    def _select_ideas(
        self,
        ideas: Sequence[IdeaRecord],
        user_preferences: Mapping[str, Any],
    ) -> list[IdeaRecord]:
        if not ideas:
            return []
        by_tag: dict[str, list[IdeaRecord]] = {}
        for idea in ideas:
            if idea.status in {"rejected", "archived"}:
                continue
            by_tag.setdefault(idea.novelty_diversity_tag, []).append(idea)

        selected: list[IdeaRecord] = []
        seen: set[str] = set()
        for tag in sorted(by_tag):
            best = sorted(
                by_tag[tag],
                key=lambda idea: _idea_rank_key(idea, user_preferences),
                reverse=True,
            )[0]
            selected.append(best)
            seen.add(best.idea_id)
            if len(selected) >= self.idea_budget:
                return selected

        remaining = [
            idea for idea in ideas if idea.idea_id not in seen and idea.status != "rejected"
        ]
        for idea in sorted(
            remaining,
            key=lambda item: _idea_rank_key(item, user_preferences),
            reverse=True,
        ):
            selected.append(idea)
            if len(selected) >= self.idea_budget:
                break
        return selected

    def _near_miss_context(
        self,
        candidates: Sequence[SelectorCandidateEvidence],
    ) -> list[SelectorCandidateEvidence]:
        explicit = [
            candidate
            for candidate in candidates
            if candidate.candidate_status in _NEAR_MISS_STATUSES
        ]
        passed_metrics = [
            candidate.primary_metric
            for candidate in candidates
            if candidate.primary_metric is not None
            and candidate.failure_category is None
            and candidate.candidate_status not in _CHAMPION_STATUSES
        ]
        if not passed_metrics:
            return explicit
        best = min(passed_metrics)
        threshold = best * (1.0 + self.near_miss_tolerance)
        metric_near_misses = [
            candidate
            for candidate in candidates
            if candidate.primary_metric is not None
            and candidate.primary_metric <= threshold
            and candidate.candidate_status not in _CHAMPION_STATUSES
        ]
        by_id = {
            candidate.candidate_id: candidate for candidate in [*explicit, *metric_near_misses]
        }
        return [by_id[key] for key in sorted(by_id)]

    def _select_candidates(
        self,
        *,
        champion_ids: Sequence[str],
        pareto_candidates: Sequence[SelectorCandidateEvidence],
        candidates: Sequence[SelectorCandidateEvidence],
    ) -> list[str]:
        selected: list[str] = []
        for candidate_id in champion_ids:
            if candidate_id not in selected:
                selected.append(candidate_id)
            if len(selected) >= self.candidate_budget:
                return selected
        for candidate in pareto_candidates:
            if candidate.candidate_id not in selected:
                selected.append(candidate.candidate_id)
            if len(selected) >= self.candidate_budget:
                return selected
        for candidate in sorted(candidates, key=_candidate_rank_key):
            if candidate.candidate_id not in selected:
                selected.append(candidate.candidate_id)
            if len(selected) >= self.candidate_budget:
                break
        return selected

    def _rationale(
        self,
        *,
        selected_ideas: Sequence[IdeaRecord],
        selected_candidate_ids: Sequence[str],
        pareto_candidates: Sequence[SelectorCandidateEvidence],
        near_misses: Sequence[SelectorCandidateEvidence],
        interesting_failures: Sequence[SelectorCandidateEvidence],
    ) -> str:
        return (
            "Selected artifact-backed ideas with a diversity-first pass, then evidence "
            "scoring from prior artifacts, risk, and user preferences. Candidate context "
            f"includes {len(selected_candidate_ids)} selected candidates, "
            f"{len(pareto_candidates)} Pareto candidates, {len(near_misses)} near misses, "
            f"and {len(interesting_failures)} interesting failures."
        )


def candidate_evidence_from_runner_node(node: Any) -> SelectorCandidateEvidence:
    """Create selector evidence from a runner node without importing runner types."""
    artifact_ids = [
        value
        for value in (
            getattr(node, "score_path", None),
            getattr(node, "candidate_record_path", None),
        )
        if value is not None
    ]
    status = _candidate_status_from_runner(node)
    return SelectorCandidateEvidence(
        candidate_id=node.node_id,
        candidate_status=status,
        family=node.family,
        representation=node.representation,
        hypothesis=node.hypothesis,
        primary_metric=getattr(node, "primary_metric", None),
        baseline_delta=None,
        pareto_vector=_pareto_vector_from_node(node),
        diversity_niche=getattr(node, "diversity_key", None),
        failure_category=getattr(node, "failure_category", None),
        artifact_ids=artifact_ids,
    )


def write_selector_decision(
    store: DiscoveryArtifactStore,
    decision: SelectorDecision,
    *,
    hidden_seed_ids: Iterable[int] = (),
) -> Path:
    """Write a selector decision under ``selector/``."""
    return store.write_json(
        Path("selector") / f"{decision.selector_decision_id}.json",
        decision,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def load_latest_selector_decision(root: Path) -> SelectorDecision | None:
    """Load the most recently written selector decision under ``root / selector``."""
    selector_dir = root / "selector"
    if not selector_dir.exists():
        return None
    paths = sorted(selector_dir.glob("selector_*.json"))
    if not paths:
        return None
    latest_path = max(paths, key=lambda path: (path.stat().st_mtime_ns, path.name))
    raw = json.loads(latest_path.read_text(encoding="utf-8"))
    return SelectorDecision.model_validate(raw)


def select_ts2_finalist_candidate(run_dir: Path) -> FinalistCandidateSelection:
    """Select one passed artifact-backed finalist for explicit TS2 stress."""
    run_dir = Path(run_dir)
    candidates = _load_promotion_selector_candidate_nodes(run_dir)
    passed = [
        candidate
        for candidate in candidates
        if candidate.status == "passed"
        and candidate.candidate_ref
        and not str(candidate.candidate_ref).startswith("builtin:")
        and _candidate_ref_exists(run_dir, str(candidate.candidate_ref))
    ]
    if not passed:
        raise ValueError("no passed artifact-backed candidate found for TS2 finalist stress")

    def rank(candidate: _PromotionSelectorCandidateNode) -> tuple[int, float, str]:
        mechanism = str(candidate.implementation_mechanism or "")
        family = str(candidate.family or "")
        source_kind = str(candidate.source_kind or "")
        artifact_backed_rank = (
            0
            if mechanism in {"trainable_module", "trained_checkpoint", "agent_candidate"}
            or family == "trainable_policy"
            or source_kind in _NN_SOURCE_KINDS
            else 1
        )
        metric = (
            float(candidate.primary_metric)
            if candidate.primary_metric is not None
            else _score_primary_metric(run_dir, candidate)
        )
        return (artifact_backed_rank, metric, candidate.node_id)

    selected = sorted(passed, key=rank)[0]
    rejected = [candidate.node_id for candidate in passed if candidate.node_id != selected.node_id]
    return FinalistCandidateSelection(
        selected_candidate_id=selected.node_id,
        selected_candidate_ref=_candidate_ref_for_cli(run_dir, str(selected.candidate_ref)),
        explanation=[
            (
                "Selected the lowest-cost passed artifact-backed candidate from "
                "candidate_store.json, preferring agent-candidate and trainable mechanisms over "
                "deterministic smoke probes."
            )
        ],
        rejected_candidate_ids=rejected,
    )


def resolve_ts2_pass_through_candidates(run_dir: Path) -> TS2PassThroughResolution:
    """Resolve TS1-passing NN candidates for TS2 pass-through from artifacts.

    The resolver is intentionally artifact-bound: candidate-store entries provide
    the candidate set, while score and candidate-record artifacts prove TS1 NN
    eligibility. Candidates that look like TS1-passed NN candidates from the
    store but lack enough artifact evidence are retained as typed exclusions
    rather than silently dropped.
    """
    run_dir = Path(run_dir)
    candidates = [
        _ts2_resolve_candidate(run_dir, candidate)
        for candidate in sorted(
            _load_promotion_selector_candidate_nodes(run_dir),
            key=lambda item: item.node_id,
        )
        if _ts2_candidate_store_nn_candidate(candidate)
    ]
    selected_count = sum(1 for candidate in candidates if candidate.resolver_status == "selected")
    excluded_count = sum(1 for candidate in candidates if candidate.resolver_status == "excluded")
    return TS2PassThroughResolution(
        run_dir=str(run_dir),
        candidate_store_path=str(run_dir / "candidate_store.json"),
        selected_count=selected_count,
        excluded_count=excluded_count,
        candidates=candidates,
    )


def select_promotion_review_candidate(run_dir: Path) -> PromotionEligibilitySelection:
    """Select the single candidate eligible for promotion review.

    Eligibility is derived from persisted artifacts only. Search-only,
    validation-only, missing, or ambiguous evidence fails closed.
    """
    candidates = evaluate_promotion_review_candidates(run_dir)
    eligible = [candidate for candidate in candidates if candidate.eligible]
    if not eligible:
        raise PromotionEligibilitySelectionError(
            "no promotion-reviewed eligible candidate found",
            candidates=candidates,
        )
    if len(eligible) > 1:
        candidate_ids = ", ".join(candidate.candidate_node_id for candidate in eligible)
        raise PromotionEligibilitySelectionError(
            f"ambiguous promotion-reviewed candidates: {candidate_ids}",
            candidates=candidates,
        )
    selected = eligible[0]
    return PromotionEligibilitySelection(
        selected_candidate_id=selected.candidate_node_id,
        explanation=selected.explanation,
        selected_candidate_artifacts=selected.artifact_refs,
        rejected_candidates=[candidate for candidate in candidates if not candidate.eligible],
    )


def evaluate_promotion_review_candidates(run_dir: Path) -> list[PromotionCandidateEligibility]:
    """Return promotion-review eligibility for every candidate-store entry."""
    run_dir = Path(run_dir)
    candidate_nodes = _load_promotion_selector_candidate_nodes(run_dir)
    tree_store = ExperimentTreeStore(run_dir)
    solution_records = load_solution_database(run_dir)
    hidden_seed_ids, hidden_seed_error = _promotion_hidden_seed_ids(run_dir)
    candidate_store_ref = _artifact_ref(
        run_dir,
        Path("candidate_store.json"),
        kind="candidate_store",
    )
    solution_database_ref = _artifact_ref(
        run_dir,
        Path("solution_database.jsonl"),
        kind="solution_memory",
        record_ids=[record.solution_record_id for record in solution_records],
    )
    return [
        _promotion_candidate_eligibility(
            run_dir,
            candidate,
            tree_store=tree_store,
            candidate_store_ref=candidate_store_ref,
            solution_records=solution_records,
            solution_database_ref=solution_database_ref,
            hidden_seed_ids=hidden_seed_ids,
            hidden_seed_error=hidden_seed_error,
        )
        for candidate in sorted(candidate_nodes, key=lambda item: item.node_id)
    ]


def promotion_review_preflight_findings(
    run_dir: Path,
    candidate_node_id: str,
) -> list[PromotionFinding]:
    """Return pre-agent promotion prerequisite findings for one candidate."""
    candidates = evaluate_promotion_review_candidates(run_dir)
    candidate = next(
        (item for item in candidates if item.candidate_node_id == candidate_node_id),
        None,
    )
    if candidate is None:
        return [
            PromotionFinding(
                severity="error",
                category="promotion_input_unknown_candidate",
                message=(f"candidate {candidate_node_id!r} is absent from candidate_store.json"),
            )
        ]
    if candidate.eligible:
        return []
    return [
        PromotionFinding(
            severity="error",
            category=f"promotion_input_{reason.category}",
            message=_preflight_reason_message(candidate.candidate_node_id, reason),
        )
        for reason in candidate.rejection_reasons
    ]


def _promotion_candidate_eligibility(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
    *,
    tree_store: ExperimentTreeStore,
    candidate_store_ref: PromotionEligibilityArtifactRef | None,
    solution_records: Sequence[SolutionDatabaseRecord],
    solution_database_ref: PromotionEligibilityArtifactRef | None,
    hidden_seed_ids: Sequence[int] | None,
    hidden_seed_error: str | None,
) -> PromotionCandidateEligibility:
    artifact_refs: list[PromotionEligibilityArtifactRef] = []
    reasons: list[PromotionCandidateRejectionReason] = []
    if candidate_store_ref is not None:
        artifact_refs.append(candidate_store_ref)
    if candidate.status != "passed":
        reasons.append(
            _reason(
                "candidate_store_not_passed",
                (
                    "candidate_store status must be 'passed' for promotion-reviewed "
                    f"eligibility, got {candidate.status!r}"
                ),
                [candidate_store_ref],
            )
        )

    score, score_ref, score_reason = _load_promotion_score(run_dir, candidate)
    if score_ref is not None:
        artifact_refs.append(score_ref)
    if score_reason is not None:
        reasons.append(score_reason)
    primary_metric = None
    if score is not None:
        primary_metric = score.metrics.get("mean_total_cost")
        reasons.extend(_score_rejection_reasons(score, score_ref))

    candidate_nodes = tree_store.nodes_for_candidate(candidate.node_id)
    promotion_stage_nodes = _promotion_stage_nodes(candidate_nodes)
    experiment_tree_ref = _artifact_ref(
        run_dir,
        Path("experiment_tree.json"),
        kind="experiment_tree",
        node_ids=[node.node_id for node in promotion_stage_nodes or candidate_nodes],
    )
    if experiment_tree_ref is not None:
        artifact_refs.append(experiment_tree_ref)
    reasons.extend(
        _experiment_tree_rejection_reasons(
            candidate.node_id,
            candidate_nodes,
            promotion_stage_nodes,
            score=score,
            experiment_tree_ref=experiment_tree_ref,
        )
    )

    analysis_reports, analysis_refs, analysis_reasons = _analysis_reports_for_candidate(
        run_dir,
        candidate.node_id,
    )
    artifact_refs.extend(analysis_refs)
    reasons.extend(analysis_reasons)
    if analysis_reports:
        reasons.extend(_analysis_rejection_reasons(analysis_reports, analysis_refs))

    candidate_solution_records = [
        record for record in solution_records if record.candidate_id == candidate.node_id
    ]
    solution_ref = (
        solution_database_ref.model_copy(
            update={
                "record_ids": [record.solution_record_id for record in candidate_solution_records]
            }
        )
        if solution_database_ref is not None
        else _artifact_ref(
            run_dir,
            Path("solution_database.jsonl"),
            kind="solution_memory",
            record_ids=[record.solution_record_id for record in candidate_solution_records],
        )
    )
    if solution_ref is not None:
        artifact_refs.append(solution_ref)
    reasons.extend(_solution_memory_rejection_reasons(candidate_solution_records, solution_ref))

    if hidden_seed_error is not None:
        reasons.append(
            _reason(
                "missing_redaction_context",
                hidden_seed_error,
                artifact_refs,
            )
        )
    elif hidden_seed_ids is not None:
        reasons.extend(_redaction_rejection_reasons(run_dir, artifact_refs, hidden_seed_ids))

    deduped_reasons = _dedupe_reasons(reasons)
    deduped_refs = _dedupe_artifact_refs(artifact_refs)
    eligible = not deduped_reasons
    explanation = (
        [
            (
                "Candidate has passed promotion-split score metadata, promotion-stage "
                "experiment-tree evidence, configured and trivial baseline comparisons, "
                "KPI evidence, analysis record, solution-memory record, and hidden-seed "
                "redaction checks."
            )
        ]
        if eligible
        else []
    )
    return PromotionCandidateEligibility(
        candidate_node_id=candidate.node_id,
        eligible=eligible,
        explanation=explanation,
        rejection_reasons=deduped_reasons,
        artifact_refs=deduped_refs,
        primary_metric=primary_metric,
        gate_execution_status=_gate_execution_status(candidate, score),
        promotion_criteria_status="passed" if eligible else "blocked",
    )


def _load_promotion_selector_candidate_nodes(
    run_dir: Path,
) -> list[_PromotionSelectorCandidateNode]:
    candidate_store_path = run_dir / "candidate_store.json"
    if not candidate_store_path.exists():
        return []
    raw = json.loads(candidate_store_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"candidate store must contain a JSON list: {candidate_store_path}")
    return [_PromotionSelectorCandidateNode.model_validate(item) for item in raw]


def _load_promotion_score(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
) -> tuple[
    DiscoveryScore | None,
    PromotionEligibilityArtifactRef | None,
    PromotionCandidateRejectionReason | None,
]:
    if candidate.score_path is None or not str(candidate.score_path).strip():
        return (
            None,
            _artifact_ref(
                run_dir,
                Path("evaluations") / candidate.node_id / "score.json",
                kind="score",
            ),
            _reason("missing_score_artifact", "candidate has no score_path", []),
        )
    score_ref = _artifact_ref(run_dir, Path(candidate.score_path), kind="score")
    score_path = _resolve_run_artifact_path(run_dir, Path(candidate.score_path))
    if score_path is None or not score_path.exists() or score_path.is_dir():
        return (
            None,
            score_ref,
            _reason(
                "missing_file",
                f"score artifact is missing or unreadable: {candidate.score_path}",
                [score_ref],
            ),
        )
    try:
        raw = json.loads(score_path.read_text(encoding="utf-8"))
        score = DiscoveryScore.model_validate(raw)
    except Exception as exc:
        return (
            None,
            score_ref,
            _reason(
                "malformed_score_metadata",
                f"score artifact is not valid DiscoveryScore metadata: {exc}",
                [score_ref],
            ),
        )
    return score, score_ref, None


def _ts2_candidate_store_nn_candidate(candidate: _PromotionSelectorCandidateNode) -> bool:
    return (
        candidate.status == "passed"
        and candidate.source_kind in _NN_SOURCE_KINDS
        and candidate.policy_search_representation in _NN_POLICY_SEARCH_REPRESENTATIONS
        and candidate.implementation_mechanism in _NN_IMPLEMENTATION_MECHANISMS
    )


def _ts2_resolve_candidate(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
) -> TS2PassThroughResolvedCandidate:
    artifact_refs = _ts2_base_artifact_refs(run_dir, candidate)
    score, score_ref, score_reason = _load_ts2_score(run_dir, candidate)
    if score_ref is not None:
        artifact_refs.append(score_ref)
    if score_reason is not None:
        return _excluded_ts2_candidate(
            run_dir,
            candidate,
            reason=score_reason[0],
            message=score_reason[1],
            artifact_refs=artifact_refs,
        )

    record, record_ref, record_reason = _load_ts2_candidate_record(run_dir, candidate)
    if record_ref is not None:
        artifact_refs.append(record_ref)
    if record_reason is not None:
        return _excluded_ts2_candidate(
            run_dir,
            candidate,
            reason=record_reason[0],
            message=record_reason[1],
            score=score,
            artifact_refs=artifact_refs,
        )
    if score is None or record is None:
        return _excluded_ts2_candidate(
            run_dir,
            candidate,
            reason="missing_score_artifact",
            message="candidate score and record artifacts are required for TS2 resolution",
            artifact_refs=artifact_refs,
        )

    eligibility_reason = _ts2_score_record_exclusion_reason(run_dir, candidate, score, record)
    if eligibility_reason is not None:
        return _excluded_ts2_candidate(
            run_dir,
            candidate,
            reason=eligibility_reason[0],
            message=eligibility_reason[1],
            score=score,
            artifact_refs=artifact_refs,
        )

    candidate_ref = str(candidate.candidate_ref or "").strip()
    candidate_ref_path = Path(candidate_ref)
    if candidate_ref.startswith("builtin:"):
        return _excluded_ts2_candidate(
            run_dir,
            candidate,
            reason="candidate_ref_not_artifact_backed",
            message="TS2 pass-through requires an artifact-backed NN candidate ref",
            score=score,
            artifact_refs=artifact_refs,
        )
    if not candidate_ref or not _candidate_ref_exists(run_dir, candidate_ref):
        return _excluded_ts2_candidate(
            run_dir,
            candidate,
            reason="candidate_ref_missing",
            message=f"candidate ref is missing or unreadable: {candidate.candidate_ref!r}",
            score=score,
            artifact_refs=artifact_refs,
        )
    candidate_ref_artifact = _ts2_artifact_ref(
        run_dir,
        candidate_ref_path,
        kind="candidate_snapshot",
        node_ids=[candidate.node_id],
    )
    if candidate_ref_artifact is not None:
        artifact_refs.append(candidate_ref_artifact)

    return TS2PassThroughResolvedCandidate(
        node_id=candidate.node_id,
        candidate_id=score.candidate_id,
        resolver_status="selected",
        candidate_ref=candidate_ref,
        candidate_ref_for_cli=_candidate_ref_for_cli(run_dir, candidate_ref),
        source_kind=str(candidate.source_kind),
        family=str(candidate.family),
        representation=str(record.representation),
        policy_search_representation=str(record.policy_search_representation),
        action_format=str(record.action_format),
        implementation_mechanism=str(record.implementation_mechanism),
        runner_status=candidate.status,
        ts1_score_status=score.status,
        ts1_seed_split=score.seed_split,
        ts1_scenario=score.scenario,
        primary_metric=score.metrics.get(score.primary_metric),
        baseline_comparison_ids=[
            comparison.baseline_id for comparison in score.baseline_comparisons
        ],
        score_path=candidate.score_path,
        candidate_record_path=candidate.candidate_record_path,
        artifact_refs=_dedupe_ts2_artifact_refs(artifact_refs),
    )


def _ts2_base_artifact_refs(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
) -> list[TS2PassThroughArtifactRef]:
    ref = _ts2_artifact_ref(
        run_dir,
        Path("candidate_store.json"),
        kind="candidate_store",
        node_ids=[candidate.node_id],
    )
    return [ref] if ref is not None else []


def _load_ts2_score(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
) -> tuple[
    DiscoveryScore | None,
    TS2PassThroughArtifactRef | None,
    tuple[TS2PassThroughExclusionReason, str] | None,
]:
    if candidate.score_path is None or not str(candidate.score_path).strip():
        return (
            None,
            _ts2_artifact_ref(
                run_dir,
                Path("evaluations") / candidate.node_id / "score.json",
                kind="score",
                node_ids=[candidate.node_id],
            ),
            ("missing_score_artifact", "candidate has no TS1 score_path"),
        )
    score_ref = _ts2_artifact_ref(
        run_dir,
        Path(candidate.score_path),
        kind="score",
        node_ids=[candidate.node_id],
    )
    score_path = _resolve_run_artifact_path(run_dir, Path(candidate.score_path))
    if score_path is None or not score_path.exists() or score_path.is_dir():
        return (
            None,
            score_ref,
            (
                "missing_score_artifact",
                f"TS1 score artifact is missing or unreadable: {candidate.score_path}",
            ),
        )
    try:
        raw = json.loads(score_path.read_text(encoding="utf-8"))
        return DiscoveryScore.model_validate(raw), score_ref, None
    except Exception as exc:
        return (
            None,
            score_ref,
            (
                "malformed_score_artifact",
                f"TS1 score artifact is not valid DiscoveryScore metadata: {exc}",
            ),
        )


def _load_ts2_candidate_record(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
) -> tuple[
    CandidateRecord | None,
    TS2PassThroughArtifactRef | None,
    tuple[TS2PassThroughExclusionReason, str] | None,
]:
    if candidate.candidate_record_path is None or not str(candidate.candidate_record_path).strip():
        return (
            None,
            _ts2_artifact_ref(
                run_dir,
                Path("evaluations") / candidate.node_id / "candidate_record.json",
                kind="candidate_record",
                node_ids=[candidate.node_id],
            ),
            ("missing_candidate_record_artifact", "candidate has no candidate_record_path"),
        )
    record_ref = _ts2_artifact_ref(
        run_dir,
        Path(candidate.candidate_record_path),
        kind="candidate_record",
        node_ids=[candidate.node_id],
    )
    record_path = _resolve_run_artifact_path(run_dir, Path(candidate.candidate_record_path))
    if record_path is None or not record_path.exists() or record_path.is_dir():
        return (
            None,
            record_ref,
            (
                "missing_candidate_record_artifact",
                (
                    "TS1 candidate record artifact is missing or unreadable: "
                    f"{candidate.candidate_record_path}"
                ),
            ),
        )
    try:
        raw = json.loads(record_path.read_text(encoding="utf-8"))
        return CandidateRecord.model_validate(raw), record_ref, None
    except Exception as exc:
        return (
            None,
            record_ref,
            (
                "malformed_candidate_record_artifact",
                f"TS1 candidate record is not valid CandidateRecord metadata: {exc}",
            ),
        )


def _ts2_score_record_exclusion_reason(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
    score: DiscoveryScore,
    record: CandidateRecord,
) -> tuple[TS2PassThroughExclusionReason, str] | None:
    if score.status != "passed":
        return ("non_passing_ts1_score", f"TS1 score status is {score.status!r}")
    if not _score_is_passing_ts1_ranking_terminal(score):
        return (
            "non_ts1_terminal_score",
            "score does not contain a passed TS1 ranking gate on test_structure_1",
        )
    baseline_ids = [comparison.baseline_id for comparison in score.baseline_comparisons]
    if not any(_is_trivial_baseline_comparison({"baseline_id": item}) for item in baseline_ids):
        return (
            "missing_ts1_baseline_comparison",
            "TS1 score must include a trivial-policy baseline comparison",
        )
    if not any(not _is_trivial_baseline_comparison({"baseline_id": item}) for item in baseline_ids):
        return (
            "missing_ts1_baseline_comparison",
            "TS1 score must include a configured baseline comparison",
        )

    metadata_matches = (
        candidate.family == record.family
        and candidate.representation == record.representation
        and candidate.policy_search_representation == record.policy_search_representation
        and candidate.implementation_mechanism == record.implementation_mechanism
    )
    if not metadata_matches:
        return (
            "metadata_mismatch",
            "candidate_store metadata does not match candidate_record metadata",
        )
    if (
        candidate.source_kind not in _NN_SOURCE_KINDS
        or record.policy_search_representation not in _NN_POLICY_SEARCH_REPRESENTATIONS
        or record.implementation_mechanism not in _NN_IMPLEMENTATION_MECHANISMS
    ):
        return (
            "non_neural_candidate_metadata",
            "candidate artifacts are not a recognized TS1 NN candidate",
        )
    if (
        record.implementation_mechanism == "agent_candidate"
        and not _ts2_agent_candidate_provenance_artifacts_complete(record, run_dir=run_dir)
    ):
        return (
            "agent_candidate_provenance_missing",
            "agent-candidate NN candidates require accepted candidate harness provenance",
        )
    if not _ts2_training_artifacts_complete(record, run_dir=run_dir):
        return (
            "missing_training_artifact",
            "trained NN candidate lacks ranking-eligible training/checkpoint artifacts",
        )
    return None


def _score_is_passing_ts1_ranking_terminal(score: DiscoveryScore) -> bool:
    if score.scenario != _TS1_SCENARIO:
        return False
    for gate in score.gates:
        gate_kind = str(gate.details.get("kind") or gate.name)
        if gate.name in _TS1_RANKING_GATE_KINDS or gate_kind in _TS1_RANKING_GATE_KINDS:
            return gate.status == "passed"
    return False


def _ts2_training_artifacts_complete(record: CandidateRecord, *, run_dir: Path) -> bool:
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
        path = _resolve_run_artifact_path(run_dir, Path(str(path_value))) if path_value else None
        if path is None or not path.exists():
            return False
    checkpoint_path = _resolve_run_artifact_path(run_dir, Path(str(record.checkpoint_path)))
    return checkpoint_path is not None and record.checkpoint_hash == _hash_text_or_file(
        str(checkpoint_path)
    )


def _ts2_agent_candidate_provenance_artifacts_complete(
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
    resolved_paths = [
        _resolve_run_artifact_path(run_dir, Path(str(value))) if value else None
        for value in required_paths
    ]
    if any(path is None or not path.is_file() for path in resolved_paths):
        return False
    output_summary_path = (
        _resolve_run_artifact_path(
            run_dir,
            Path(str(provenance.candidate_workspace_output_summary_path)),
        )
        if provenance.candidate_workspace_output_summary_path
        else None
    )
    return (
        output_summary_path is not None
        and provenance.output_summary_hash == _hash_text_or_file(str(output_summary_path))
    )


def _excluded_ts2_candidate(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
    *,
    reason: TS2PassThroughExclusionReason,
    message: str,
    artifact_refs: Sequence[TS2PassThroughArtifactRef],
    score: DiscoveryScore | None = None,
) -> TS2PassThroughResolvedCandidate:
    diagnostics = _ts2_exclusion_diagnostics(
        run_dir,
        candidate,
        reason=reason,
        message=message,
        artifact_refs=artifact_refs,
    )
    return TS2PassThroughResolvedCandidate(
        node_id=candidate.node_id,
        candidate_id=score.candidate_id if score is not None else None,
        resolver_status="excluded",
        exclusion_reason=reason,
        exclusion_message=message,
        candidate_ref=candidate.candidate_ref,
        candidate_ref_for_cli=(
            _candidate_ref_for_cli(run_dir, candidate.candidate_ref)
            if candidate.candidate_ref
            else None
        ),
        source_kind=str(candidate.source_kind),
        family=str(candidate.family),
        representation=str(candidate.representation),
        policy_search_representation=str(candidate.policy_search_representation),
        action_format=str(candidate.action_format),
        implementation_mechanism=str(candidate.implementation_mechanism),
        runner_status=candidate.status,
        ts1_score_status=score.status if score is not None else None,
        ts1_seed_split=score.seed_split if score is not None else None,
        ts1_scenario=score.scenario if score is not None else None,
        primary_metric=score.metrics.get(score.primary_metric) if score is not None else None,
        baseline_comparison_ids=(
            [comparison.baseline_id for comparison in score.baseline_comparisons]
            if score is not None
            else []
        ),
        score_path=candidate.score_path,
        candidate_record_path=candidate.candidate_record_path,
        artifact_refs=_dedupe_ts2_artifact_refs(artifact_refs),
        diagnostics=diagnostics,
    )


def _ts2_exclusion_diagnostics(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
    *,
    reason: TS2PassThroughExclusionReason,
    message: str,
    artifact_refs: Sequence[TS2PassThroughArtifactRef],
) -> list[ContractDiagnostic]:
    impact = "blocked_artifact_contract" if reason in _TS2_CONTRACT_EXCLUSION_REASONS else "none"
    severity = "error" if impact == "blocked_artifact_contract" else "info"
    return [
        contract_diagnostic(
            code=f"TS2_EXCLUSION_{str(reason).upper()}",
            severity=severity,
            classification_impact=impact,
            missing_or_invalid_field=_ts2_exclusion_field(reason),
            producer=_ts2_exclusion_producer(reason),
            consumer="inventory-lab discover-ts2-pass-through",
            owner=_ts2_exclusion_owner(reason),
            owning_contract="src/inventory_lab/discovery/models.py TS2PassThroughResolution",
            path_or_command=_ts2_exclusion_path(run_dir, candidate, reason, artifact_refs),
            redacted_remediation_hint=_ts2_exclusion_hint(reason, message),
        )
    ]


def _ts2_exclusion_field(reason: TS2PassThroughExclusionReason) -> str:
    fields = {
        "candidate_ref_missing": "candidate_store[].candidate_ref",
        "candidate_ref_not_artifact_backed": "candidate_store[].candidate_ref",
        "missing_candidate_record_artifact": "candidate_store[].candidate_record_path",
        "missing_score_artifact": "candidate_store[].score_path",
        "malformed_candidate_record_artifact": "CandidateRecord",
        "malformed_score_artifact": "DiscoveryScore",
        "metadata_mismatch": "candidate_store/candidate_record metadata parity",
        "missing_ts1_baseline_comparison": "DiscoveryScore.baseline_comparisons",
        "missing_training_artifact": "CandidateRecord.training_artifacts",
        "non_neural_candidate_metadata": "CandidateRecord.policy_search_representation",
        "non_passing_ts1_score": "DiscoveryScore.status",
        "non_ts1_terminal_score": "DiscoveryScore.gates.ts1_search_ranking",
        "agent_candidate_provenance_missing": "CandidateRecord.implementation_provenance",
        "opencode_provenance_missing": "CandidateRecord.implementation_provenance",
        "ts2_gate_not_configured": "gates.ts2_scaled_stress",
        "ts2_gate_target_mismatch": "gates.ts2_scaled_stress.target",
        "evaluation_exception": "discover-evaluate ts2_scaled_stress",
    }
    return fields.get(reason, str(reason))


def _ts2_exclusion_producer(reason: TS2PassThroughExclusionReason) -> str:
    if reason in {"candidate_ref_missing", "candidate_ref_not_artifact_backed"}:
        return "candidate_store.json"
    if "score" in reason:
        return "discover-evaluate TS1 score artifact"
    if "candidate_record" in reason or reason in {
        "metadata_mismatch",
        "missing_training_artifact",
        "non_neural_candidate_metadata",
        "agent_candidate_provenance_missing",
        "opencode_provenance_missing",
    }:
        return "discover-evaluate candidate record artifact"
    if reason.startswith("ts2_gate"):
        return "configs/discovery/baseline.yaml"
    return "persisted TS1 discovery artifacts"


def _ts2_exclusion_owner(reason: TS2PassThroughExclusionReason) -> str:
    if reason.startswith("ts2_gate"):
        return "TS2 pass-through gate contract"
    if reason == "non_passing_ts1_score":
        return "TS1 candidate eligibility"
    return "TS2 pass-through artifact contract"


def _ts2_exclusion_path(
    run_dir: Path,
    candidate: _PromotionSelectorCandidateNode,
    reason: TS2PassThroughExclusionReason,
    artifact_refs: Sequence[TS2PassThroughArtifactRef],
) -> str:
    for kind in _ts2_exclusion_ref_kinds(reason):
        ref = next((item for item in artifact_refs if item.kind == kind), None)
        if ref is not None:
            return ref.path
    if reason in {"candidate_ref_missing", "candidate_ref_not_artifact_backed"}:
        return str(candidate.candidate_ref or "candidate_store.json")
    if reason == "missing_score_artifact":
        return str(candidate.score_path or Path("evaluations") / candidate.node_id / "score.json")
    if reason == "missing_candidate_record_artifact":
        return str(
            candidate.candidate_record_path
            or Path("evaluations") / candidate.node_id / "candidate_record.json"
        )
    return "candidate_store.json"


def _ts2_exclusion_ref_kinds(reason: TS2PassThroughExclusionReason) -> tuple[str, ...]:
    if "score" in reason or reason == "missing_ts1_baseline_comparison":
        return ("score",)
    if "candidate_record" in reason or reason in {
        "metadata_mismatch",
        "missing_training_artifact",
        "non_neural_candidate_metadata",
        "agent_candidate_provenance_missing",
        "opencode_provenance_missing",
    }:
        return ("candidate_record",)
    return ("candidate_store",)


def _ts2_exclusion_hint(reason: TS2PassThroughExclusionReason, message: str) -> str:
    if reason == "non_passing_ts1_score":
        return "Candidate did not pass TS1; no producer/consumer contract repair is implied."
    hints = {
        "candidate_ref_missing": (
            "Persist an artifact-backed candidate_ref in candidate_store.json."
        ),
        "candidate_ref_not_artifact_backed": (
            "Use an artifact-backed NN candidate snapshot rather than a builtin reference."
        ),
        "missing_score_artifact": "Regenerate or restore the TS1 DiscoveryScore artifact.",
        "malformed_score_artifact": "Repair the TS1 score JSON to match DiscoveryScore.",
        "missing_candidate_record_artifact": "Regenerate or restore the CandidateRecord artifact.",
        "malformed_candidate_record_artifact": (
            "Repair the candidate record JSON to match CandidateRecord."
        ),
        "metadata_mismatch": "Regenerate candidate_store and candidate_record from the same run.",
        "missing_ts1_baseline_comparison": (
            "Regenerate TS1 scoring with configured and trivial baseline comparisons."
        ),
        "missing_training_artifact": (
            "Restore ranking-eligible training config, checkpoint, hashes, and curves."
        ),
        "non_neural_candidate_metadata": (
            "Keep TS2 pass-through limited to artifact-backed TS1 NN candidates."
        ),
        "non_ts1_terminal_score": "Regenerate a terminal TS1 ranking score on test_structure_1.",
        "agent_candidate_provenance_missing": (
            "Restore accepted candidate harness implementation provenance for the candidate."
        ),
        "opencode_provenance_missing": (
            "Restore accepted legacy OpenCode implementation provenance for the candidate."
        ),
        "ts2_gate_not_configured": "Restore the ts2_scaled_stress gate in discovery config.",
        "ts2_gate_target_mismatch": "Repair the ts2_scaled_stress target and action shape.",
        "evaluation_exception": "Inspect the redacted TS2 evaluator failure and rerun.",
    }
    return hints.get(reason, message)


def _ts2_artifact_ref(
    run_dir: Path,
    path: Path,
    *,
    kind: str,
    node_ids: Sequence[str] = (),
    record_ids: Sequence[str] = (),
) -> TS2PassThroughArtifactRef | None:
    ref = _artifact_ref(
        run_dir,
        path,
        kind=kind,
        node_ids=node_ids,
        record_ids=record_ids,
    )
    if ref is None:
        return None
    return TS2PassThroughArtifactRef(
        kind=ref.kind,
        path=ref.path,
        hash=ref.hash,
        node_ids=ref.node_ids,
        record_ids=ref.record_ids,
    )


def _dedupe_ts2_artifact_refs(
    refs: Sequence[TS2PassThroughArtifactRef],
) -> list[TS2PassThroughArtifactRef]:
    by_key = {(ref.kind, ref.path, tuple(ref.node_ids), tuple(ref.record_ids)): ref for ref in refs}
    return [by_key[key] for key in sorted(by_key)]


def _hash_text_or_file(value: str) -> str:
    path = Path(value)
    if path.exists() and path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _score_primary_metric(run_dir: Path, candidate: _PromotionSelectorCandidateNode) -> float:
    score, _score_ref, _reason = _load_promotion_score(run_dir, candidate)
    if score is None:
        return float("inf")
    value = score.metrics.get(score.primary_metric)
    return float(value) if value is not None else float("inf")


def _candidate_ref_exists(run_dir: Path, candidate_ref: str) -> bool:
    path = Path(candidate_ref)
    candidates = [path] if path.is_absolute() else [run_dir / path, path]
    return any(candidate.exists() and candidate.is_file() for candidate in candidates)


def _candidate_ref_for_cli(run_dir: Path, candidate_ref: str) -> str:
    path = Path(candidate_ref)
    if path.is_absolute() or path.exists():
        return str(path)
    return str(run_dir / path)


def _score_rejection_reasons(
    score: DiscoveryScore,
    score_ref: PromotionEligibilityArtifactRef | None,
) -> list[PromotionCandidateRejectionReason]:
    reasons: list[PromotionCandidateRejectionReason] = []
    if score.status != "passed":
        reasons.append(
            _reason(
                "non_passing_score_metadata",
                f"stored score status must be 'passed', got {score.status!r}",
                [score_ref],
            )
        )
    if score.seed_split != "promotion":
        reasons.append(
            _reason(
                "non_promotion_score_metadata",
                (f"stored score seed_split must be 'promotion', got {score.seed_split!r}"),
                [score_ref],
            )
        )
    if "mean_total_cost" not in score.metrics:
        reasons.append(
            _reason(
                "missing_score_metric",
                "stored score metrics must include mean_total_cost",
                [score_ref],
            )
        )
    return reasons


def _gate_execution_status(
    candidate: _PromotionSelectorCandidateNode,
    score: DiscoveryScore | None,
) -> str:
    if score is not None:
        return score.status
    return candidate.status


def _experiment_tree_rejection_reasons(
    candidate_node_id: str,
    candidate_nodes: Sequence[ExperimentTreeNode],
    promotion_stage_nodes: Sequence[ExperimentTreeNode],
    *,
    score: DiscoveryScore | None,
    experiment_tree_ref: PromotionEligibilityArtifactRef | None,
) -> list[PromotionCandidateRejectionReason]:
    reasons: list[PromotionCandidateRejectionReason] = []
    if not candidate_nodes:
        return [
            _reason(
                "missing_experiment_tree_evidence",
                f"candidate {candidate_node_id!r} has no experiment-tree evidence",
                [experiment_tree_ref],
            )
        ]
    if not promotion_stage_nodes:
        reasons.append(
            _reason(
                "missing_promotion_stage_evidence",
                (
                    "candidate has no passed promotion-split replication or "
                    "aggregation experiment-tree node"
                ),
                [experiment_tree_ref],
            )
        )
        return reasons
    metric_nodes = [node for node in promotion_stage_nodes if "mean_total_cost" in node.metrics]
    if not metric_nodes:
        reasons.append(
            _reason(
                "missing_held_out_evidence",
                ("promotion-stage experiment-tree nodes must include original mean_total_cost"),
                [experiment_tree_ref],
            )
        )
    comparisons = [
        comparison for node in promotion_stage_nodes for comparison in node.baseline_comparisons
    ]
    if not comparisons:
        reasons.append(
            _reason(
                "missing_baseline_comparison",
                "promotion-stage evidence must include baseline comparisons",
                [experiment_tree_ref],
            )
        )
    else:
        if not any(not _is_trivial_baseline_comparison(item) for item in comparisons):
            reasons.append(
                _reason(
                    "missing_configured_baseline_comparison",
                    "promotion-stage evidence must compare against the configured baseline",
                    [experiment_tree_ref],
                )
            )
        if not any(_is_trivial_baseline_comparison(item) for item in comparisons):
            reasons.append(
                _reason(
                    "missing_trivial_policy_comparison",
                    "promotion-stage evidence must compare against a trivial policy",
                    [experiment_tree_ref],
                )
            )
        if any(not _baseline_comparison_has_crn_or_reason(item) for item in comparisons):
            reasons.append(
                _reason(
                    "missing_common_random_numbers",
                    "baseline comparisons must use CRN or record a non-CRN reason",
                    [experiment_tree_ref],
                )
            )
        if not any(_improves_configured_baseline(item) for item in comparisons):
            reasons.append(
                _reason(
                    "missing_held_out_baseline_improvement",
                    "promotion evidence must improve mean_total_cost over a configured baseline",
                    [experiment_tree_ref],
                )
            )
    if not _has_kpi_evidence(score, promotion_stage_nodes):
        reasons.append(
            _reason(
                "missing_kpi_evidence",
                "promotion evidence must include KPI metrics or guardrail evidence",
                [experiment_tree_ref],
            )
        )
    return reasons


def _analysis_reports_for_candidate(
    run_dir: Path,
    candidate_node_id: str,
) -> tuple[
    list[AnalysisReport],
    list[PromotionEligibilityArtifactRef],
    list[PromotionCandidateRejectionReason],
]:
    reports: list[AnalysisReport] = []
    refs: list[PromotionEligibilityArtifactRef] = []
    reasons: list[PromotionCandidateRejectionReason] = []
    report_paths = sorted((run_dir / "analysis").glob("*/analysis_report.json"))
    for report_path in report_paths:
        ref = _artifact_ref(run_dir, report_path, kind="analysis")
        try:
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            report = AnalysisReport.model_validate(raw)
        except Exception:
            continue
        if report.candidate_id != candidate_node_id:
            continue
        if ref is not None:
            refs.append(ref.model_copy(update={"record_ids": [report.analysis_report_id]}))
        reports.append(report)
    if not reports:
        expected_ref = _artifact_ref(
            run_dir,
            Path("analysis") / candidate_node_id / "analysis_report.json",
            kind="analysis",
        )
        if expected_ref is not None:
            refs.append(expected_ref)
        reasons.append(
            _reason(
                "missing_analysis_record",
                "candidate has no typed analysis_report.json record",
                [expected_ref],
            )
        )
    return reports, refs, reasons


def _analysis_rejection_reasons(
    reports: Sequence[AnalysisReport],
    refs: Sequence[PromotionEligibilityArtifactRef],
) -> list[PromotionCandidateRejectionReason]:
    allowed_statuses = {"promotion_candidate", "champion", "human_accepted"}
    reasons: list[PromotionCandidateRejectionReason] = []
    if any(_analysis_report_supports_promotion(report) for report in reports):
        return reasons

    statuses = sorted({str(report.candidate_status) for report in reports})
    if not any(report.candidate_status in allowed_statuses for report in reports):
        reasons.append(
            _reason(
                "analysis_not_promotion_candidate",
                (
                    "analysis record must classify the candidate as promotion_candidate, "
                    f"champion, or human_accepted; got {statuses}"
                ),
                refs,
            )
        )
    if not any(report.credible_scientific_improvement for report in reports):
        reasons.append(
            _reason(
                "analysis_not_credible_scientific_improvement",
                "analysis record must mark the evidence as a credible scientific improvement",
                refs,
            )
        )
    if not any(_analysis_has_required_baseline_evidence(report) for report in reports):
        reasons.append(
            _reason(
                "analysis_missing_baseline_or_trivial_anchor",
                (
                    "analysis record must cite configured-baseline and trivial-policy "
                    "promotion evidence"
                ),
                refs,
            )
        )
    if not any(_analysis_has_kpi_evidence(report) for report in reports):
        reasons.append(
            _reason(
                "analysis_missing_kpi_evidence",
                "analysis record must include KPI movement evidence",
                refs,
            )
        )
    if not any(_analysis_guardrails_permit_promotion(report) for report in reports):
        reasons.append(
            _reason(
                "analysis_guardrail_not_passing",
                "analysis guardrail status must permit promotion review",
                refs,
            )
        )
    if not reasons:
        reasons.append(
            _reason(
                "analysis_not_promotion_ready",
                "no single analysis record satisfies all promotion-review prerequisites",
                refs,
            )
        )
    return reasons


def _analysis_report_supports_promotion(report: AnalysisReport) -> bool:
    allowed_statuses = {"promotion_candidate", "champion", "human_accepted"}
    return (
        report.candidate_status in allowed_statuses
        and report.credible_scientific_improvement
        and _analysis_has_required_baseline_evidence(report)
        and _analysis_has_kpi_evidence(report)
        and _analysis_guardrails_permit_promotion(report)
    )


def _analysis_has_required_baseline_evidence(report: AnalysisReport) -> bool:
    baseline = report.baseline_comparison
    configured = baseline.get("configured_baseline_comparisons")
    trivial = baseline.get("trivial_policy_comparisons")
    return (
        baseline.get("status") == "present"
        and baseline.get("better_than_baseline") is True
        and bool(configured)
        and bool(trivial)
    )


def _analysis_has_kpi_evidence(report: AnalysisReport) -> bool:
    metrics = report.kpi_movement.get("metrics")
    return (
        any(key in report.kpi_movement for key in _KPI_METRIC_KEYS)
        or (isinstance(metrics, Mapping) and any(key in metrics for key in _KPI_METRIC_KEYS))
        or report.kpi_movement.get("primary_metric_value") is not None
    )


def _analysis_guardrails_permit_promotion(report: AnalysisReport) -> bool:
    status = report.guardrail_status.strip().lower()
    return bool(status) and not (status.startswith("failed") or status.startswith("blocked"))


def _solution_memory_rejection_reasons(
    records: Sequence[SolutionDatabaseRecord],
    solution_ref: PromotionEligibilityArtifactRef | None,
) -> list[PromotionCandidateRejectionReason]:
    if not records:
        return [
            _reason(
                "missing_solution_memory_record",
                "candidate has no typed solution_database.jsonl record",
                [solution_ref],
            )
        ]
    allowed_statuses = {"promotion_candidate", "champion", "human_accepted"}
    reasons: list[PromotionCandidateRejectionReason] = []
    if not any(record.candidate_status in allowed_statuses for record in records):
        statuses = sorted({str(record.candidate_status) for record in records})
        reasons.append(
            _reason(
                "solution_memory_not_promotion_candidate",
                (
                    "solution memory must classify the candidate as promotion_candidate, "
                    f"champion, or human_accepted; got {statuses}"
                ),
                [solution_ref],
            )
        )
    if not any(record.analysis_report_ids for record in records):
        reasons.append(
            _reason(
                "solution_memory_missing_analysis_link",
                "solution memory must cite the analysis report used for promotion review",
                [solution_ref],
            )
        )
    return reasons


def _redaction_rejection_reasons(
    run_dir: Path,
    artifact_refs: Sequence[PromotionEligibilityArtifactRef],
    hidden_seed_ids: Sequence[int],
) -> list[PromotionCandidateRejectionReason]:
    reasons: list[PromotionCandidateRejectionReason] = []
    for ref in artifact_refs:
        if ref.hash is None:
            continue
        path = run_dir / ref.path
        if not path.exists() or path.is_dir():
            continue
        leaked = find_seed_id_leaks(
            path.read_text(encoding="utf-8", errors="ignore"),
            hidden_seed_ids,
        )
        if leaked:
            reasons.append(
                _reason(
                    "redaction_check_failed",
                    f"artifact {ref.path} leaks hidden promotion seed IDs: {leaked}",
                    [ref],
                )
            )
    return reasons


def _promotion_hidden_seed_ids(run_dir: Path) -> tuple[list[int] | None, str | None]:
    run_summary = run_dir / "run_summary.json"
    if not run_summary.exists():
        return None, "cannot verify hidden promotion seed redaction without run_summary.json"
    try:
        raw = json.loads(run_summary.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, f"cannot verify hidden promotion seed redaction: {exc}"
    if not isinstance(raw, dict) or not isinstance(raw.get("discovery_config"), str):
        return None, "cannot verify hidden promotion seed redaction without discovery_config"
    config_path = Path(raw["discovery_config"])
    if not config_path.exists():
        fallback = run_dir / config_path
        if not fallback.exists():
            return None, "cannot verify hidden promotion seed redaction without discovery config"
        config_path = fallback
    discovery_config = load_discovery_config(config_path)
    promotion_bundle = load_seed_bundle(discovery_config.seeds.promotion)
    return promotion_bundle.seed_ids, None


def _promotion_stage_nodes(
    nodes: Sequence[ExperimentTreeNode],
) -> list[ExperimentTreeNode]:
    return [
        node
        for node in nodes
        if node.status == "passed"
        and node.seed_split == "promotion"
        and node.node_type in _PROMOTION_STAGE_NODE_TYPES
    ]


def _has_kpi_evidence(
    score: DiscoveryScore | None,
    nodes: Sequence[ExperimentTreeNode],
) -> bool:
    if score is not None and any(key in score.metrics for key in _KPI_METRIC_KEYS):
        return True
    return any(
        node.kpi_guardrails or any(key in node.metrics for key in _KPI_METRIC_KEYS)
        for node in nodes
    )


def _is_trivial_baseline_comparison(comparison: Mapping[str, Any]) -> bool:
    baseline_id = str(comparison.get("baseline_id", "")).lower()
    return any(marker in baseline_id for marker in _TRIVIAL_BASELINE_MARKERS)


def _baseline_comparison_has_crn_or_reason(comparison: Mapping[str, Any]) -> bool:
    if comparison.get("common_random_numbers") is True:
        return True
    reason = comparison.get("reason")
    return (
        comparison.get("common_random_numbers") is False
        and isinstance(reason, str)
        and bool(reason.strip())
    )


def _improves_configured_baseline(comparison: Mapping[str, Any]) -> bool:
    if _is_trivial_baseline_comparison(comparison):
        return False
    if not _baseline_comparison_has_crn_or_reason(comparison):
        return False
    delta = comparison.get("delta_mean_total_cost")
    return isinstance(delta, int | float) and float(delta) < 0.0


def _artifact_ref(
    run_dir: Path,
    path: Path,
    *,
    kind: str,
    node_ids: Sequence[str] = (),
    record_ids: Sequence[str] = (),
) -> PromotionEligibilityArtifactRef | None:
    resolved = _resolve_run_artifact_path(run_dir, path)
    if resolved is None:
        return PromotionEligibilityArtifactRef(
            kind=kind,
            path=path.as_posix(),
            node_ids=list(node_ids),
            record_ids=list(record_ids),
        )
    try:
        relative = resolved.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return PromotionEligibilityArtifactRef(
            kind=kind,
            path=path.as_posix(),
            node_ids=list(node_ids),
            record_ids=list(record_ids),
        )
    file_hash = _file_sha256(resolved) if resolved.exists() and resolved.is_file() else None
    return PromotionEligibilityArtifactRef(
        kind=kind,
        path=relative,
        hash=file_hash,
        node_ids=list(node_ids),
        record_ids=list(record_ids),
    )


def _resolve_run_artifact_path(run_dir: Path, path: Path) -> Path | None:
    candidates = [path] if path.is_absolute() else [run_dir / path, path]
    for candidate in candidates:
        try:
            candidate.resolve().relative_to(run_dir.resolve())
        except ValueError:
            continue
        if candidate.exists():
            return candidate
    first = candidates[0]
    try:
        first.resolve().relative_to(run_dir.resolve())
    except ValueError:
        return None
    return first


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reason(
    category: str,
    message: str,
    refs: Sequence[PromotionEligibilityArtifactRef | None],
) -> PromotionCandidateRejectionReason:
    return PromotionCandidateRejectionReason(
        category=category,
        message=message,
        artifact_refs=[ref.path for ref in refs if ref is not None],
    )


def _preflight_reason_message(
    candidate_node_id: str,
    reason: PromotionCandidateRejectionReason,
) -> str:
    cited = f" Artifacts: {', '.join(reason.artifact_refs)}." if reason.artifact_refs else ""
    return f"{candidate_node_id}: {reason.message}{cited}"


def _dedupe_reasons(
    reasons: Sequence[PromotionCandidateRejectionReason],
) -> list[PromotionCandidateRejectionReason]:
    by_key = {
        (
            reason.category,
            reason.message,
            tuple(reason.artifact_refs),
        ): reason
        for reason in reasons
    }
    return [by_key[key] for key in sorted(by_key)]


def _dedupe_artifact_refs(
    refs: Sequence[PromotionEligibilityArtifactRef],
) -> list[PromotionEligibilityArtifactRef]:
    by_key = {(ref.kind, ref.path, tuple(ref.node_ids), tuple(ref.record_ids)): ref for ref in refs}
    return [by_key[key] for key in sorted(by_key)]


def _candidate_status_from_runner(node: Any) -> str:
    if getattr(node, "failure_category", None) is not None:
        return "interesting_failure"
    status = node.status
    if status == "passed":
        return "search_win"
    if status == "failed":
        return "static_failed"
    return "generated"


def _pareto_vector_from_node(node: Any) -> dict[str, float]:
    node_vector = getattr(node, "pareto_vector", None)
    if isinstance(node_vector, dict) and node_vector:
        return {
            str(key): float(value)
            for key, value in node_vector.items()
            if isinstance(value, int | float)
        }
    metric = getattr(node, "primary_metric", None)
    runtime = getattr(node, "runtime_sec", None)
    memory = getattr(node, "peak_memory_bytes", None)
    vector: dict[str, float] = {}
    if metric is not None:
        vector["mean_total_cost"] = float(metric)
    if runtime is not None:
        vector["runtime_sec"] = float(runtime)
    if memory is not None:
        vector["peak_memory_bytes"] = float(memory)
    return vector


def _idea_rank_key(idea: IdeaRecord, user_preferences: Mapping[str, Any]) -> float:
    prefer_tags = set(user_preferences.get("prefer_tags", ()))
    avoid_tags = set(user_preferences.get("avoid_tags", ()))
    score = 1.0
    score += 0.2 * len(idea.prior_evidence_artifact_ids)
    score += 0.15 * len(idea.ablation_requirements)
    if idea.novelty_diversity_tag in prefer_tags:
        score += 0.5
    if idea.novelty_diversity_tag in avoid_tags:
        score -= 0.5
    score += 0.1 * len(set(idea.user_preference_tags).intersection(prefer_tags))
    score -= _RISK_PENALTY.get(idea.risk.lower(), 0.2)
    return score


def _candidate_rank_key(candidate: SelectorCandidateEvidence) -> tuple[int, float, str]:
    failure_rank = 1 if candidate.failure_category else 0
    metric = candidate.primary_metric if candidate.primary_metric is not None else float("inf")
    return (failure_rank, metric, candidate.candidate_id)


def _pareto_frontier(
    candidates: Sequence[SelectorCandidateEvidence],
) -> list[SelectorCandidateEvidence]:
    vector_candidates = [
        candidate
        for candidate in candidates
        if candidate.pareto_vector
        and candidate.failure_category is None
        and all(value == value for value in candidate.pareto_vector.values())
    ]
    if not vector_candidates:
        return []
    frontier: list[SelectorCandidateEvidence] = []
    for candidate in vector_candidates:
        dominated = False
        for other in vector_candidates:
            if other.candidate_id == candidate.candidate_id:
                continue
            if _dominates(other.pareto_vector, candidate.pareto_vector):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=_candidate_rank_key)


def _dominates(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    common = set(left).intersection(right)
    if not common:
        return False
    no_worse = all(left[key] <= right[key] for key in common)
    strictly_better = any(left[key] < right[key] for key in common)
    return no_worse and strictly_better


def _diversity_coverage(
    selected_ideas: Sequence[IdeaRecord],
    candidates: Sequence[SelectorCandidateEvidence],
) -> dict[str, Any]:
    return {
        "idea_tags": dict(Counter(idea.novelty_diversity_tag for idea in selected_ideas)),
        "candidate_niches": dict(
            Counter(
                candidate.diversity_niche or candidate.representation for candidate in candidates
            )
        ),
    }


def _next_actions(
    selected_ideas: Sequence[IdeaRecord],
    combination_plan_id: str | None,
) -> list[str]:
    actions = ["write_task_packet"]
    if len(selected_ideas) >= 2:
        actions.append("plan_combination_ablation")
    if combination_plan_id is not None:
        actions.append("evaluate_combination")
    return actions


def _stable_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


__all__ = [
    "EvidenceBackedSelector",
    "FinalistCandidateSelection",
    "PromotionCandidateEligibility",
    "PromotionCandidateRejectionReason",
    "PromotionEligibilityArtifactRef",
    "PromotionEligibilitySelection",
    "PromotionEligibilitySelectionError",
    "SelectorCandidateEvidence",
    "TS2PassThroughResolution",
    "candidate_evidence_from_runner_node",
    "evaluate_promotion_review_candidates",
    "load_latest_selector_decision",
    "promotion_review_preflight_findings",
    "resolve_ts2_pass_through_candidates",
    "select_promotion_review_candidate",
    "select_ts2_finalist_candidate",
    "write_selector_decision",
]
