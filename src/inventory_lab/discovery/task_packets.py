"""Coding task-packet generation.

Task packets are downstream orchestration artifacts for human or coding-agent
implementation. They constrain candidate-local work and preserve reproducible
inputs; they do not define simulator, evaluator, rollout, reward, cost, KPI,
graph, demand, lead-time, or ranking semantics.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .constants import OPENCODE_REQUIRED_CODING_PROFILE
from .evaluator import load_discovery_config, load_seed_bundle
from .ideas import IdeaCatalog, idea_record_path
from .models import BaselineEvidencePack, CodingTaskPacket, IdeaRecord, SelectorDecision
from .prompts import (
    build_coding_prompt_artifact,
    candidate_api_contract,
    candidate_metadata_template,
    governance_constraints,
    prompt_evaluation_plan,
    stable_hash,
    write_prompt_artifacts,
)
from .selector import load_latest_selector_decision


class TaskPacketBoundaryError(ValueError):
    """Raised when selected task context crosses the candidate-local boundary."""


@dataclass(frozen=True)
class TaskPacketArtifactBundle:
    """Paths and models written for one coding task packet."""

    task_packet: CodingTaskPacket
    task_packet_path: Path
    prompt_path: Path
    prompt_metadata_path: Path


def write_task_packet_for_selector_decision(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    selector_decision: SelectorDecision | None = None,
    ideas: Sequence[IdeaRecord] | None = None,
    baseline_pack_path: Path | None = None,
    created_at: str | None = None,
    coding_agent_profile: str | None = OPENCODE_REQUIRED_CODING_PROFILE,
) -> TaskPacketArtifactBundle:
    """Write one prompt and ``CodingTaskPacket`` for a selector decision."""
    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    store = DiscoveryArtifactStore(run_dir)
    decision = selector_decision or _require_latest_selector_decision(run_dir)
    if ideas is not None:
        available_ideas = list(ideas)
    else:
        available_ideas = IdeaCatalog(run_dir).records_for_ids(
            decision.selected_idea_ids,
            max_items=max(1, len(decision.selected_idea_ids)),
            budget=discovery_config.context_budgets.get("idea_catalog"),
        ).ideas
    selected_ideas = _selected_ideas_for_decision(available_ideas, decision)
    _validate_candidate_local_boundary(
        selected_ideas,
        allowed_mutation_surface=discovery_config.candidate.mutation_scope,
    )

    resolved_baseline_path = _resolve_baseline_pack_path(run_dir, baseline_pack_path)
    baseline_pack = (
        read_json_artifact(resolved_baseline_path, BaselineEvidencePack)
        if resolved_baseline_path is not None and resolved_baseline_path.exists()
        else None
    )
    input_artifact_hashes = _input_artifact_hashes(
        run_dir=run_dir,
        selected_ideas=selected_ideas,
        selector_decision=decision,
        baseline_pack_path=resolved_baseline_path,
    )
    prompt = build_coding_prompt_artifact(
        discovery_config,
        ideas=selected_ideas,
        selector_decision=decision,
        baseline_pack=baseline_pack,
        baseline_pack_path=resolved_baseline_path,
        input_artifact_hashes=input_artifact_hashes,
    )
    prompt_path, prompt_metadata_path = write_prompt_artifacts(
        store,
        prompt,
        hidden_seed_ids=hidden_seed_ids,
    )

    task_packet = build_coding_task_packet(
        discovery_config,
        ideas=selected_ideas,
        selector_decision=decision,
        baseline_pack=baseline_pack,
        prompt_id=prompt.prompt_id,
        prompt_hash=prompt.prompt_hash,
        input_artifact_hashes=input_artifact_hashes,
        created_at=created_at,
        coding_agent_profile=coding_agent_profile,
    )
    task_packet_path = store.write_json(
        Path("task_packets") / f"{task_packet.task_packet_id}.json",
        task_packet,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return TaskPacketArtifactBundle(
        task_packet=task_packet,
        task_packet_path=task_packet_path,
        prompt_path=prompt_path,
        prompt_metadata_path=prompt_metadata_path,
    )


def build_coding_task_packet(
    discovery_config: Any,
    *,
    ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    baseline_pack: BaselineEvidencePack | None,
    prompt_id: str,
    prompt_hash: str,
    input_artifact_hashes: Mapping[str, str],
    created_at: str | None = None,
    coding_agent_profile: str | None = OPENCODE_REQUIRED_CODING_PROFILE,
) -> CodingTaskPacket:
    """Build one validated ``CodingTaskPacket`` from seed-redacted inputs."""
    if not ideas:
        raise ValueError("at least one selected idea is required")
    created = created_at or datetime.now(UTC).isoformat()
    baseline_pack_id = (
        baseline_pack.baseline_pack_id if baseline_pack is not None else "baseline_pack_pending"
    )
    id_hash = stable_hash(
        {
            "prompt_id": prompt_id,
            "idea_ids": [idea.idea_id for idea in ideas],
            "selector_decision_id": selector_decision.selector_decision_id,
            "baseline_pack_id": baseline_pack_id,
        }
    )
    task_packet_id = f"task_{id_hash[:12]}"
    candidate_metadata = candidate_metadata_template(discovery_config, ideas)
    candidate_metadata.update(
        {
            "task_packet_id": task_packet_id,
            "idea_ids": [idea.idea_id for idea in ideas],
            "selector_decision_id": selector_decision.selector_decision_id,
            "artifact_output_dir": f"candidates/{task_packet_id}",
        }
    )
    payload: dict[str, Any] = {
        "task_packet_id": task_packet_id,
        "created_at": created,
        "prompt_id": prompt_id,
        "idea_ids": [idea.idea_id for idea in ideas],
        "selector_decision_id": selector_decision.selector_decision_id,
        "baseline_pack_id": baseline_pack_id,
        "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
        "candidate_api_contract": candidate_api_contract(discovery_config),
        "candidate_metadata_template": candidate_metadata,
        "expected_outputs": _expected_outputs(task_packet_id),
        "artifact_output_dir": f"candidates/{task_packet_id}",
        "review_gate_requirements": _review_gate_requirements(),
        "evaluation_plan": _task_packet_evaluation_plan(discovery_config, selector_decision),
        "governance_constraints": governance_constraints(discovery_config),
        "task_packet_hash": "pending",
        "prompt_hash": prompt_hash,
        "input_artifact_hashes": dict(sorted(input_artifact_hashes.items())),
        "human_approval_id": None,
        "coding_agent_profile": coding_agent_profile,
        "repair_context": _repair_context(selector_decision),
        "ablation_plan_id": _ablation_plan_id(selector_decision),
        "combination_parent_ids": _combination_parent_ids(selector_decision),
    }
    payload["task_packet_hash"] = stable_hash(payload)
    return CodingTaskPacket.model_validate(payload)


def _require_latest_selector_decision(run_dir: Path) -> SelectorDecision:
    decision = load_latest_selector_decision(run_dir)
    if decision is None:
        raise ValueError(f"no selector decision found under {run_dir / 'selector'}")
    return decision


def _selected_ideas_for_decision(
    ideas: Sequence[IdeaRecord],
    decision: SelectorDecision,
) -> list[IdeaRecord]:
    requested = set(decision.selected_idea_ids)
    if not requested:
        raise ValueError("selector decision has no selected ideas")
    selected = [idea for idea in ideas if idea.idea_id in requested]
    missing = sorted(requested - {idea.idea_id for idea in selected})
    if missing:
        raise ValueError(f"selector decision references missing idea IDs: {missing}")
    return sorted(selected, key=lambda idea: idea.idea_id)


def _validate_candidate_local_boundary(
    ideas: Sequence[IdeaRecord],
    *,
    allowed_mutation_surface: Iterable[str],
) -> None:
    allowed = set(allowed_mutation_surface)
    forbidden = set(governance_constraints_stub()["forbidden_mutation_surfaces"])
    config_forbidden = sorted(allowed.intersection(forbidden))
    if config_forbidden:
        raise TaskPacketBoundaryError(
            f"discovery config allows simulator-semantic mutation surface(s): {config_forbidden}"
        )
    for idea in ideas:
        idea_surfaces = set(idea.mutation_surface)
        disallowed = sorted(idea_surfaces - allowed)
        if disallowed:
            raise TaskPacketBoundaryError(
                f"idea {idea.idea_id} uses disallowed mutation surface(s): {disallowed}"
            )
        forbidden_idea_surfaces = sorted(idea_surfaces.intersection(forbidden))
        if forbidden_idea_surfaces:
            raise TaskPacketBoundaryError(
                f"idea {idea.idea_id} requests simulator-semantic mutation surface(s): "
                f"{forbidden_idea_surfaces}"
            )


def governance_constraints_stub() -> dict[str, Any]:
    """Return boundary constants without requiring a config object."""
    return {
        "forbidden_mutation_surfaces": [
            "simulator_transition",
            "simulator_feasibility",
            "reward",
            "cost",
            "kpi",
            "demand",
            "lead_time",
            "graph",
            "rollout",
            "evaluator_scoring",
        ]
    }


def _resolve_baseline_pack_path(
    run_dir: Path,
    baseline_pack_path: Path | None,
) -> Path | None:
    if baseline_pack_path is not None:
        if not baseline_pack_path.exists():
            raise FileNotFoundError(f"baseline evidence pack not found: {baseline_pack_path}")
        return baseline_pack_path
    default_path = run_dir / "baseline" / "baseline_evidence_pack.json"
    if default_path.exists():
        return default_path
    return None


def _input_artifact_hashes(
    *,
    run_dir: Path,
    selected_ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    baseline_pack_path: Path | None,
) -> dict[str, str]:
    paths: dict[str, Path] = {}
    if baseline_pack_path is not None:
        paths[str(baseline_pack_path)] = baseline_pack_path
    selector_path = run_dir / "selector" / f"{selector_decision.selector_decision_id}.json"
    if selector_path.exists():
        paths[str(selector_path)] = selector_path
    for idea in selected_ideas:
        path = run_dir / idea_record_path(idea)
        if path.exists():
            paths[str(path)] = path
    hashes = {name: _hash_path(path) for name, path in sorted(paths.items())}
    if not hashes:
        hashes["selector_decision"] = stable_hash(selector_decision.model_dump(mode="json"))
    return hashes


def _hash_path(path: Path) -> str:
    if not path.exists():
        return hashlib.sha256(str(path).encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _expected_outputs(task_packet_id: str) -> dict[str, Any]:
    return {
        "candidate_file": f"candidates/{task_packet_id}/candidate.py",
        "candidate_config": f"candidates/{task_packet_id}/candidate_config.json",
        "candidate_metadata": "CANDIDATE_METADATA in candidate.py",
        "required_metadata_fields": [
            "task_packet_id",
            "idea_ids",
            "selector_decision_id",
            "family",
            "representation",
            "policy_search_representation",
            "hypothesis",
            "mdp_declaration",
            "allowed_imports",
            "mutation_scope",
            "device",
            "budgets",
        ],
    }


def _review_gate_requirements() -> dict[str, Any]:
    return {
        "static_scan_required": True,
        "candidate_metadata_complete": True,
        "no_simulator_semantic_changes": True,
        "no_evaluator_loopholes": True,
        "no_hidden_seed_access": True,
        "no_hidden_cpu_sync": True,
        "side_effect_boundary": "candidate_artifact_dir_only",
        "simulation_requires_accepted_review": True,
    }


def _task_packet_evaluation_plan(
    discovery_config: Any,
    selector_decision: SelectorDecision,
) -> dict[str, Any]:
    plan = prompt_evaluation_plan(discovery_config)
    plan.update(
        {
            "selector_decision_id": selector_decision.selector_decision_id,
            "selected_candidate_ids": list(selector_decision.selected_candidate_ids),
            "common_random_numbers": discovery_config.seeds.common_random_numbers,
        }
    )
    return plan


def _repair_context(selector_decision: SelectorDecision) -> dict[str, Any] | None:
    failure_ids = selector_decision.interesting_failure_context.get("candidate_ids")
    failure_categories = selector_decision.interesting_failure_context.get("failure_categories")
    if not failure_ids and not failure_categories:
        return None
    return {
        "interesting_failure_candidate_ids": failure_ids or [],
        "failure_categories": failure_categories or {},
    }


def _ablation_plan_id(selector_decision: SelectorDecision) -> str | None:
    ablation_plan = selector_decision.ablation_plan
    if not ablation_plan:
        return None
    plan_id = ablation_plan.get("ablation_plan_id")
    return str(plan_id) if plan_id else None


def _combination_parent_ids(selector_decision: SelectorDecision) -> list[str]:
    if selector_decision.combination_plan_id is None:
        return []
    return list(selector_decision.selected_idea_ids)


__all__ = [
    "TaskPacketArtifactBundle",
    "TaskPacketBoundaryError",
    "build_coding_task_packet",
    "write_task_packet_for_selector_decision",
]
