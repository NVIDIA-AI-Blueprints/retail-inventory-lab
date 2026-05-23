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
from .models import CandidateStatus, IdeaRecord, SelectorDecision

_CHAMPION_STATUSES = {"champion", "human_accepted", "promotion_candidate"}
_NEAR_MISS_STATUSES = {"valid_but_worse", "search_win", "validation_win", "stress_win"}
_INTERESTING_FAILURE_STATUSES = {"interesting_failure"}
_RISK_PENALTY = {"low": 0.0, "medium": 0.15, "high": 0.35}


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
    "SelectorCandidateEvidence",
    "candidate_evidence_from_runner_node",
    "load_latest_selector_decision",
    "write_selector_decision",
]
