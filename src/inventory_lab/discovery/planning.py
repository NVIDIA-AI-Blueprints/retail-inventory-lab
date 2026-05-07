"""Standalone Phase 3 candidate-planning artifact workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import DiscoveryArtifactStore
from .combination import (
    CombinationConflictError,
    IdeaCombinationPlan,
    plan_idea_combination,
    write_combination_plan,
)
from .evaluator import load_discovery_config, load_seed_bundle
from .ideas import idea_record_path, load_idea_records
from .models import IdeaRecord, SelectorDecision
from .nat_runner import OptionalNatWorkflowResult, prepare_optional_nat_workflow
from .nat_tools import NatMode
from .runner import CandidateStore
from .selector import (
    EvidenceBackedSelector,
    candidate_evidence_from_runner_node,
    write_selector_decision,
)
from .task_packets import TaskPacketArtifactBundle, write_task_packet_for_selector_decision


@dataclass(frozen=True)
class DiscoveryPlanCandidatesResult:
    """Returned by ``discover-plan-candidates`` local selector planning."""

    run_dir: Path
    ideas: list[IdeaRecord]
    selector_decision: SelectorDecision
    selector_decision_path: Path
    combination_plan: IdeaCombinationPlan | None
    combination_plan_path: Path | None
    task_packet_bundle: TaskPacketArtifactBundle | None
    interactive_selection_path: Path | None = None
    nat_result: OptionalNatWorkflowResult | None = None


def run_discover_plan_candidates(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    idea_ids: list[str] | None = None,
    idea_budget: int = 4,
    candidate_budget: int = 4,
    combine: bool = True,
    user_preference_tags: list[str] | None = None,
    baseline_pack: Path | None = None,
    interactive: bool = False,
    nat_mode: NatMode | None = None,
    nat_workflow_config: Path | None = None,
) -> DiscoveryPlanCandidatesResult:
    """Write a selector decision and optional combination plan from run artifacts."""
    if idea_budget <= 0 or candidate_budget <= 0:
        raise ValueError("idea_budget and candidate_budget must be positive")

    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    store = DiscoveryArtifactStore(run_dir)
    if interactive and not idea_ids:
        raise ValueError("interactive planning requires explicit idea_ids")
    ideas = _selected_ideas(run_dir, idea_ids)
    candidates = _candidate_evidence(run_dir)
    input_artifact_ids = _input_artifact_ids(run_dir, ideas, candidates)
    nat_result = _maybe_prepare_nat_workflow(
        discovery_config=discovery_config,
        run_dir=run_dir,
        hidden_seed_ids=hidden_seed_ids,
        nat_mode=nat_mode,
        nat_workflow_config=nat_workflow_config,
        input_artifact_ids=input_artifact_ids or [str(discovery_config_path)],
    )
    selector = EvidenceBackedSelector(
        idea_budget=idea_budget,
        candidate_budget=candidate_budget,
    )
    decision = selector.select(
        ideas=ideas,
        candidates=candidates,
        input_artifact_ids=input_artifact_ids,
        user_preferences=_user_preferences(
            user_preference_tags=user_preference_tags,
            interactive=interactive,
            idea_ids=[idea.idea_id for idea in ideas],
        ),
    )

    combination_plan: IdeaCombinationPlan | None = None
    combination_plan_path: Path | None = None
    selected = [idea for idea in ideas if idea.idea_id in set(decision.selected_idea_ids)]
    if combine and len(selected) >= 2:
        try:
            combination_plan = plan_idea_combination(
                selected,
                allowed_mutation_surface=discovery_config.candidate.mutation_scope,
                created_at=decision.created_at,
            )
            combination_plan_path = write_combination_plan(
                store,
                combination_plan,
                hidden_seed_ids=hidden_seed_ids,
            )
            decision = selector.select(
                ideas=ideas,
                candidates=candidates,
                input_artifact_ids=input_artifact_ids,
                user_preferences=_user_preferences(
                    user_preference_tags=user_preference_tags,
                    interactive=interactive,
                    idea_ids=[idea.idea_id for idea in ideas],
                ),
                combination_plan_id=combination_plan.combination_plan_id,
                ablation_plan=combination_plan.ablation_plan,
                created_at=decision.created_at,
            )
        except CombinationConflictError:
            combination_plan = None
            combination_plan_path = None

    selector_decision_path = write_selector_decision(
        store,
        decision,
        hidden_seed_ids=hidden_seed_ids,
    )
    interactive_selection_path = (
        _write_interactive_selection(
            store,
            decision=decision,
            idea_ids=[idea.idea_id for idea in ideas],
            hidden_seed_ids=hidden_seed_ids,
        )
        if interactive
        else None
    )
    task_packet_bundle = write_task_packet_for_selector_decision(
        discovery_config_path,
        run_dir=run_dir,
        selector_decision=decision,
        ideas=ideas,
        baseline_pack_path=baseline_pack,
    )
    return DiscoveryPlanCandidatesResult(
        run_dir=run_dir,
        ideas=ideas,
        selector_decision=decision,
        selector_decision_path=selector_decision_path,
        combination_plan=combination_plan,
        combination_plan_path=combination_plan_path,
        task_packet_bundle=task_packet_bundle,
        interactive_selection_path=interactive_selection_path,
        nat_result=nat_result,
    )


def _selected_ideas(run_dir: Path, idea_ids: list[str] | None) -> list[IdeaRecord]:
    ideas = load_idea_records(run_dir)
    if idea_ids:
        requested = set(idea_ids)
        ideas = [idea for idea in ideas if idea.idea_id in requested]
        missing = sorted(requested - {idea.idea_id for idea in ideas})
        if missing:
            raise ValueError(f"requested idea IDs were not found: {missing}")
    if not ideas:
        raise ValueError(f"no idea artifacts found under {run_dir / 'ideas'}")
    return ideas


def _candidate_evidence(run_dir: Path) -> list[Any]:
    store_path = run_dir / "candidate_store.json"
    if not store_path.exists():
        return []
    store = CandidateStore(run_dir, resume=True)
    return [
        candidate_evidence_from_runner_node(node)
        for node in store.nodes
        if node.evaluated
    ]


def _input_artifact_ids(run_dir: Path, ideas: list[IdeaRecord], candidates: list[Any]) -> list[str]:
    ids: list[str] = []
    store_path = run_dir / "candidate_store.json"
    if store_path.exists():
        ids.append(str(store_path))
    ids.extend(str(run_dir / idea_record_path(idea)) for idea in ideas)
    for candidate in candidates:
        ids.extend(candidate.artifact_ids)
    return sorted(dict.fromkeys(ids))


def _user_preferences(
    *,
    user_preference_tags: list[str] | None,
    interactive: bool,
    idea_ids: list[str],
) -> dict[str, Any]:
    preferences: dict[str, Any] = {"prefer_tags": user_preference_tags or []}
    if interactive:
        preferences.update(
            {
                "interactive": True,
                "interactive_selected_idea_ids": idea_ids,
                "selection_source": "human_cli",
            }
        )
    return preferences


def _write_interactive_selection(
    store: DiscoveryArtifactStore,
    *,
    decision: SelectorDecision,
    idea_ids: list[str],
    hidden_seed_ids: list[int],
) -> Path:
    relative_path = (
        Path("human_interaction")
        / f"interactive_idea_selection_{decision.selector_decision_id}.json"
    )
    return store.write_json(
        relative_path,
        {
            "schema_version": 1,
            "selection_id": f"interactive_idea_selection_{decision.selector_decision_id}",
            "selector_decision_id": decision.selector_decision_id,
            "selected_idea_ids": idea_ids,
            "permission_state": "explicit_human_selection",
            "seed_redaction": {
                "promotion_seed_ids_visible": False,
                "hidden_stress_paths_visible": False,
            },
        },
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _maybe_prepare_nat_workflow(
    *,
    discovery_config: Any,
    run_dir: Path,
    hidden_seed_ids: list[int],
    nat_mode: NatMode | None,
    nat_workflow_config: Path | None,
    input_artifact_ids: list[str],
) -> OptionalNatWorkflowResult | None:
    configured_nat = getattr(discovery_config, "nat", None)
    mode = nat_mode or (configured_nat.mode if configured_nat is not None else "disabled")
    if mode == "disabled":
        return None
    workflow_config = (
        nat_workflow_config
        or Path("configs/discovery/nat/plan_candidates.yaml")
    )
    return prepare_optional_nat_workflow(
        workflow_config,
        run_dir=run_dir,
        input_artifact_ids=input_artifact_ids,
        proposed_command_or_task="discover-plan-candidates",
        output_artifact_ids=["selector/latest", "nat_trace"],
        hidden_seed_ids=hidden_seed_ids,
        requested_mode=mode,
    )


__all__ = [
    "DiscoveryPlanCandidatesResult",
    "run_discover_plan_candidates",
]
