"""Coding task-packet generation.

Task packets are downstream orchestration artifacts for human or coding-agent
implementation. They constrain candidate-local work and preserve reproducible
inputs; they do not define simulator, evaluator, rollout, reward, cost, KPI,
graph, demand, lead-time, or ranking semantics.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryConfig, DiscoveryContextBudgetConfig

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .candidate_workspace_contract import (
    candidate_artifact_output_dir,
    task_packet_expected_outputs,
)
from .constants import (
    RUNTIME_NEUTRAL_CODING_PROFILE,
    forbidden_mutation_surfaces,
    forbidden_requested_mutation_surfaces,
    mutation_surface_contract_entries,
    validate_mutation_surface_contract,
)
from .context_pack import assert_context_pack_redacted, validate_context_pack_hash
from .evaluator import load_discovery_config, load_seed_bundle
from .ideas import IdeaCatalog, idea_record_path
from .models import (
    BaselineEvidencePack,
    CodingTaskPacket,
    DiscoveryContextBudgetReport,
    DiscoveryContextPack,
    IdeaRecord,
    SelectorDecision,
)
from .prompts import (
    build_coding_prompt_artifact,
    candidate_api_contract,
    candidate_metadata_template,
    governance_constraints,
    prompt_contract_refs,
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


@dataclass(frozen=True)
class PromptArtifactBundle:
    """Paths and model written for one coding prompt artifact."""

    prompt_id: str
    prompt_hash: str
    prompt_path: Path
    prompt_metadata_path: Path


@dataclass(frozen=True)
class _TaskPacketBuildContext:
    discovery_config: DiscoveryConfig
    hidden_seed_ids: list[int]
    store: DiscoveryArtifactStore
    decision: SelectorDecision
    selected_ideas: list[IdeaRecord]
    baseline_pack: BaselineEvidencePack | None
    baseline_pack_path: Path | None
    input_artifact_hashes: dict[str, str]
    context_pack_ref: dict[str, Any]
    context_pack_budget_report: dict[str, Any]


_CONTEXT_PACK_ARTIFACT_ID = Path("context") / "context_pack.json"
_DEFAULT_TASK_PACKET_BUDGET = DiscoveryContextBudgetConfig(
    max_items=16,
    max_chars_per_item=1500,
    max_total_chars=20000,
    max_bytes=64 * 1024,
)


def write_task_packet_for_selector_decision(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    selector_decision: SelectorDecision | None = None,
    ideas: Sequence[IdeaRecord] | None = None,
    baseline_pack_path: Path | None = None,
    created_at: str | None = None,
    coding_agent_profile: str | None = RUNTIME_NEUTRAL_CODING_PROFILE,
    materialization_key: str | None = None,
) -> TaskPacketArtifactBundle:
    """Write one prompt and ``CodingTaskPacket`` for a selector decision."""
    context = _task_packet_build_context(
        discovery_config_path,
        run_dir=run_dir,
        selector_decision=selector_decision,
        ideas=ideas,
        baseline_pack_path=baseline_pack_path,
    )
    prompt = build_coding_prompt_artifact(
        context.discovery_config,
        ideas=context.selected_ideas,
        selector_decision=context.decision,
        baseline_pack=context.baseline_pack,
        baseline_pack_path=context.baseline_pack_path,
        input_artifact_hashes=context.input_artifact_hashes,
        context_pack_ref=context.context_pack_ref,
        context_pack_budget_report=context.context_pack_budget_report,
    )
    prompt_path, prompt_metadata_path = write_prompt_artifacts(
        context.store,
        prompt,
        hidden_seed_ids=context.hidden_seed_ids,
    )

    task_packet = build_coding_task_packet(
        context.discovery_config,
        ideas=context.selected_ideas,
        selector_decision=context.decision,
        baseline_pack=context.baseline_pack,
        prompt_id=prompt.prompt_id,
        prompt_hash=prompt.prompt_hash,
        input_artifact_hashes=context.input_artifact_hashes,
        context_pack_ref=context.context_pack_ref,
        context_pack_budget_report=context.context_pack_budget_report,
        created_at=created_at,
        coding_agent_profile=coding_agent_profile,
        materialization_key=materialization_key,
    )
    task_packet_path = context.store.write_json(
        Path("task_packets") / f"{task_packet.task_packet_id}.json",
        task_packet,
        hidden_seed_ids=context.hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return TaskPacketArtifactBundle(
        task_packet=task_packet,
        task_packet_path=task_packet_path,
        prompt_path=prompt_path,
        prompt_metadata_path=prompt_metadata_path,
    )


def write_prompt_for_selector_decision(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    selector_decision: SelectorDecision | None = None,
    ideas: Sequence[IdeaRecord] | None = None,
    baseline_pack_path: Path | None = None,
) -> PromptArtifactBundle:
    """Write one prompt artifact without writing the downstream task packet."""
    context = _task_packet_build_context(
        discovery_config_path,
        run_dir=run_dir,
        selector_decision=selector_decision,
        ideas=ideas,
        baseline_pack_path=baseline_pack_path,
    )
    prompt = build_coding_prompt_artifact(
        context.discovery_config,
        ideas=context.selected_ideas,
        selector_decision=context.decision,
        baseline_pack=context.baseline_pack,
        baseline_pack_path=context.baseline_pack_path,
        input_artifact_hashes=context.input_artifact_hashes,
        context_pack_ref=context.context_pack_ref,
        context_pack_budget_report=context.context_pack_budget_report,
    )
    prompt_path, prompt_metadata_path = write_prompt_artifacts(
        context.store,
        prompt,
        hidden_seed_ids=context.hidden_seed_ids,
    )
    return PromptArtifactBundle(
        prompt_id=prompt.prompt_id,
        prompt_hash=prompt.prompt_hash,
        prompt_path=prompt_path,
        prompt_metadata_path=prompt_metadata_path,
    )


def write_task_packet_for_existing_prompt(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    prompt_id: str,
    prompt_hash: str,
    selector_decision: SelectorDecision | None = None,
    ideas: Sequence[IdeaRecord] | None = None,
    baseline_pack_path: Path | None = None,
    created_at: str | None = None,
    coding_agent_profile: str | None = RUNTIME_NEUTRAL_CODING_PROFILE,
    materialization_key: str | None = None,
) -> tuple[CodingTaskPacket, Path]:
    """Write one task packet after the prompt artifact has been materialized."""
    if not prompt_id.strip() or not prompt_hash.strip():
        raise ValueError("prompt_id and prompt_hash must be provided")
    context = _task_packet_build_context(
        discovery_config_path,
        run_dir=run_dir,
        selector_decision=selector_decision,
        ideas=ideas,
        baseline_pack_path=baseline_pack_path,
    )
    prompt_metadata_path = run_dir / "prompts" / f"{prompt_id}.json"
    if not prompt_metadata_path.exists():
        raise ValueError(f"prompt metadata artifact is missing: {prompt_metadata_path}")
    prompt_metadata = json.loads(prompt_metadata_path.read_text(encoding="utf-8"))
    if prompt_metadata.get("prompt_hash") != prompt_hash:
        raise ValueError("prompt metadata hash does not match task-packet input")
    task_packet = build_coding_task_packet(
        context.discovery_config,
        ideas=context.selected_ideas,
        selector_decision=context.decision,
        baseline_pack=context.baseline_pack,
        prompt_id=prompt_id,
        prompt_hash=prompt_hash,
        input_artifact_hashes=context.input_artifact_hashes,
        context_pack_ref=context.context_pack_ref,
        context_pack_budget_report=context.context_pack_budget_report,
        created_at=created_at,
        coding_agent_profile=coding_agent_profile,
        materialization_key=materialization_key,
    )
    task_packet_path = context.store.write_json(
        Path("task_packets") / f"{task_packet.task_packet_id}.json",
        task_packet,
        hidden_seed_ids=context.hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return task_packet, task_packet_path


def build_coding_task_packet(
    discovery_config: DiscoveryConfig,
    *,
    ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    baseline_pack: BaselineEvidencePack | None,
    prompt_id: str,
    prompt_hash: str,
    input_artifact_hashes: Mapping[str, str],
    context_pack_ref: Mapping[str, Any] | None = None,
    context_pack_budget_report: Mapping[str, Any] | None = None,
    created_at: str | None = None,
    coding_agent_profile: str | None = RUNTIME_NEUTRAL_CODING_PROFILE,
    materialization_key: str | None = None,
) -> CodingTaskPacket:
    """Build one validated ``CodingTaskPacket`` from seed-redacted inputs."""
    if not ideas:
        raise ValueError("at least one selected idea is required")
    normalized_materialization_key = _normalize_materialization_key(materialization_key)
    created = created_at or datetime.now(UTC).isoformat()
    baseline_pack_id = (
        baseline_pack.baseline_pack_id if baseline_pack is not None else "baseline_pack_pending"
    )
    id_hash_payload: dict[str, Any] = {
        "prompt_id": prompt_id,
        "idea_ids": [idea.idea_id for idea in ideas],
        "selector_decision_id": selector_decision.selector_decision_id,
        "baseline_pack_id": baseline_pack_id,
    }
    if normalized_materialization_key is not None:
        id_hash_payload["materialization_key"] = normalized_materialization_key
    id_hash = stable_hash(id_hash_payload)
    task_packet_id = f"task_{id_hash[:12]}"
    api_contract = candidate_api_contract(discovery_config)
    constraints = governance_constraints(discovery_config)
    evaluation_plan = _task_packet_evaluation_plan(discovery_config, selector_decision)
    contract_refs = prompt_contract_refs(
        candidate_api=api_contract,
        governance=constraints,
        evaluation=evaluation_plan,
    )
    candidate_metadata = candidate_metadata_template(discovery_config, ideas)
    candidate_metadata.update(
        {
            "task_packet_id": task_packet_id,
            "idea_ids": [idea.idea_id for idea in ideas],
            "selector_decision_id": selector_decision.selector_decision_id,
            "artifact_output_dir": candidate_artifact_output_dir(task_packet_id),
        }
    )
    if normalized_materialization_key is not None:
        candidate_metadata["task_packet_materialization_key"] = normalized_materialization_key
    payload: dict[str, Any] = {
        "task_packet_id": task_packet_id,
        "created_at": created,
        "prompt_id": prompt_id,
        "idea_ids": [idea.idea_id for idea in ideas],
        "selector_decision_id": selector_decision.selector_decision_id,
        "baseline_pack_id": baseline_pack_id,
        "allowed_mutation_surface": list(discovery_config.candidate.mutation_scope),
        "allowed_mutation_surface_contract": mutation_surface_contract_entries(
            discovery_config.candidate.mutation_scope
        ),
        "candidate_api_contract": api_contract,
        "candidate_metadata_template": candidate_metadata,
        "expected_outputs": _expected_outputs(task_packet_id),
        "artifact_output_dir": candidate_artifact_output_dir(task_packet_id),
        "review_gate_requirements": _review_gate_requirements(),
        "evaluation_plan": evaluation_plan,
        "governance_constraints": constraints,
        "task_packet_hash": "pending",
        "prompt_hash": prompt_hash,
        "input_artifact_hashes": dict(sorted(input_artifact_hashes.items())),
        "context_pack_ref": _json_ready_mapping(context_pack_ref),
        "context_pack_budget_report": _json_ready_mapping(context_pack_budget_report),
        "contract_refs": contract_refs,
        "budget_report": {},
        "human_approval_id": None,
        "coding_agent_profile": coding_agent_profile or RUNTIME_NEUTRAL_CODING_PROFILE,
        "repair_context": _repair_context(selector_decision),
        "ablation_plan_id": _ablation_plan_id(selector_decision),
        "combination_parent_ids": _combination_parent_ids(selector_decision),
    }
    payload = _finalize_task_packet_budget_and_hash(
        payload,
        budget=discovery_config.context_budgets.get("task_packet", _DEFAULT_TASK_PACKET_BUDGET),
    )
    return CodingTaskPacket.model_validate(payload)


def _normalize_materialization_key(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        raise ValueError("task-packet materialization key must not be empty")
    return normalized


def _task_packet_build_context(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    selector_decision: SelectorDecision | None,
    ideas: Sequence[IdeaRecord] | None,
    baseline_pack_path: Path | None,
) -> _TaskPacketBuildContext:
    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    store = DiscoveryArtifactStore(run_dir)
    decision = selector_decision or _require_latest_selector_decision(run_dir)
    if ideas is not None:
        available_ideas = list(ideas)
    else:
        available_ideas = (
            IdeaCatalog(run_dir)
            .records_for_ids(
                decision.selected_idea_ids,
                max_items=max(1, len(decision.selected_idea_ids)),
                budget=discovery_config.context_budgets.get("idea_catalog"),
            )
            .ideas
        )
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
    context_pack_ref, context_pack_budget_report = _context_pack_reference_for_task(
        run_dir,
        selected_ideas=selected_ideas,
        selector_decision=decision,
        hidden_seed_ids=hidden_seed_ids,
    )
    input_artifact_hashes = _input_artifact_hashes(
        run_dir=run_dir,
        selected_ideas=selected_ideas,
        selector_decision=decision,
        baseline_pack_path=resolved_baseline_path,
        context_pack_ref=context_pack_ref,
    )
    return _TaskPacketBuildContext(
        discovery_config=discovery_config,
        hidden_seed_ids=hidden_seed_ids,
        store=store,
        decision=decision,
        selected_ideas=selected_ideas,
        baseline_pack=baseline_pack,
        baseline_pack_path=resolved_baseline_path,
        input_artifact_hashes=input_artifact_hashes,
        context_pack_ref=context_pack_ref,
        context_pack_budget_report=context_pack_budget_report,
    )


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
    allowed = tuple(allowed_mutation_surface)
    config_forbidden = forbidden_requested_mutation_surfaces(allowed)
    if config_forbidden:
        raise TaskPacketBoundaryError(
            f"discovery config allows simulator-semantic mutation surface(s): {config_forbidden}"
        )
    for idea in ideas:
        idea_surfaces = tuple(idea.mutation_surface_contract or idea.mutation_surface)
        try:
            validate_mutation_surface_contract(
                idea_surfaces,
                allowed_mutation_surface=allowed,
            )
        except ValueError as exc:
            raise TaskPacketBoundaryError(
                f"idea {idea.idea_id} uses disallowed mutation surface(s): {exc}"
            ) from exc


def governance_constraints_stub() -> dict[str, Any]:
    """Return boundary constants without requiring a config object."""
    return {"forbidden_mutation_surfaces": forbidden_mutation_surfaces()}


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


def _context_pack_reference_for_task(
    run_dir: Path,
    *,
    selected_ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    hidden_seed_ids: Iterable[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    context_path = run_dir / _CONTEXT_PACK_ARTIFACT_ID
    if not context_path.exists():
        return {}, {}
    pack = read_json_artifact(context_path, DiscoveryContextPack)
    validate_context_pack_hash(pack)
    assert_context_pack_redacted(pack, hidden_seed_ids=hidden_seed_ids)
    selected_ids = {idea.idea_id for idea in selected_ideas}
    selected_ids.update(selector_decision.selected_idea_ids)
    context_ids = {entry.idea_id for entry in pack.idea_catalog}
    missing = sorted(selected_ids - context_ids)
    if missing:
        raise ValueError(
            f"selected idea IDs are not present in the validated context pack: {missing}"
        )
    evidence_hashes = sorted({ref.evidence_pack_hash for ref in pack.candidate_evidence})
    ref = {
        "context_pack_artifact_id": _CONTEXT_PACK_ARTIFACT_ID.as_posix(),
        "context_pack_id": pack.context_pack_id,
        "context_pack_hash": pack.context_pack_hash,
        "hash_basis": pack.hash_basis,
        "selected_idea_ids": sorted(selected_ids),
        "candidate_evidence_pack_hashes": evidence_hashes,
        "candidate_evidence_section_count": len(pack.candidate_evidence),
    }
    budget_report = {
        section: report.model_dump(mode="json") for section, report in pack.budget_report.items()
    }
    return ref, budget_report


def _context_pack_hash_from_ref(context_pack_ref: Mapping[str, Any] | None) -> str | None:
    if not context_pack_ref:
        return None
    value = context_pack_ref.get("context_pack_hash")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _input_artifact_hashes(
    *,
    run_dir: Path,
    selected_ideas: Sequence[IdeaRecord],
    selector_decision: SelectorDecision,
    baseline_pack_path: Path | None,
    context_pack_ref: Mapping[str, Any] | None,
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
    context_hash = _context_pack_hash_from_ref(context_pack_ref)
    if context_hash is not None:
        hashes[_CONTEXT_PACK_ARTIFACT_ID.as_posix()] = context_hash
    if not hashes:
        hashes["selector_decision"] = stable_hash(selector_decision.model_dump(mode="json"))
    return hashes


def _hash_path(path: Path) -> str:
    if not path.exists():
        return hashlib.sha256(str(path).encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finalize_task_packet_budget_and_hash(
    payload: dict[str, Any],
    *,
    budget: DiscoveryContextBudgetConfig,
) -> dict[str, Any]:
    finalized = dict(payload)
    source_count = (
        len(finalized.get("idea_ids", []))
        + (1 if finalized.get("context_pack_ref") else 0)
        + len(finalized.get("contract_refs", {}))
    )
    source_count = max(1, source_count)
    for _ in range(3):
        report = _budget_report_for_json(
            finalized,
            budget=budget,
            raw_source_count=source_count,
            included_count=source_count,
            omitted_count=0,
            inclusion_reason="compact_task_packet_context_pack_and_contract_refs",
        )
        finalized["budget_report"] = {"task_packet": report.model_dump(mode="json")}
        hash_payload = dict(finalized)
        hash_payload["task_packet_hash"] = "pending"
        finalized["task_packet_hash"] = stable_hash(hash_payload)
    task_packet_report = DiscoveryContextBudgetReport.model_validate(
        finalized["budget_report"]["task_packet"]
    )
    _assert_budget_within_limits("task_packet", task_packet_report)
    return finalized


def _budget_report_for_json(
    payload: Any,
    *,
    budget: DiscoveryContextBudgetConfig,
    raw_source_count: int,
    included_count: int,
    omitted_count: int,
    inclusion_reason: str,
) -> DiscoveryContextBudgetReport:
    emitted_chars, emitted_bytes = _json_size(payload)
    truncation_reason: str | None = None
    if included_count > budget.max_items:
        truncation_reason = _append_reason(truncation_reason, "max_items")
    if emitted_chars > budget.max_total_chars:
        truncation_reason = _append_reason(truncation_reason, "max_total_chars")
    if budget.max_bytes is not None and emitted_bytes > budget.max_bytes:
        truncation_reason = _append_reason(truncation_reason, "max_bytes")
    return DiscoveryContextBudgetReport(
        max_items=budget.max_items,
        max_chars_per_item=budget.max_chars_per_item,
        max_total_chars=budget.max_total_chars,
        max_bytes=budget.max_bytes,
        raw_source_count=raw_source_count,
        included_count=included_count,
        omitted_count=omitted_count,
        emitted_chars=emitted_chars,
        emitted_bytes=emitted_bytes,
        truncation_reason=truncation_reason,
        inclusion_reason=inclusion_reason,
    )


def _assert_budget_within_limits(
    section_name: str,
    report: DiscoveryContextBudgetReport,
) -> None:
    failures: list[str] = []
    if report.included_count > report.max_items:
        failures.append(f"items {report.included_count} > {report.max_items}")
    if report.emitted_chars > report.max_total_chars:
        failures.append(f"chars {report.emitted_chars} > {report.max_total_chars}")
    if report.max_bytes is not None and report.emitted_bytes > report.max_bytes:
        failures.append(f"bytes {report.emitted_bytes} > {report.max_bytes}")
    if failures:
        raise ValueError(f"{section_name} exceeds configured budget: {', '.join(failures)}")


def _json_size(payload: Any) -> tuple[int, int]:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return len(rendered), len(rendered.encode("utf-8"))


def _append_reason(existing: str | None, reason: str) -> str:
    if existing is None:
        return reason
    if reason in existing.split("+"):
        return existing
    return f"{existing}+{reason}"


def _json_ready_mapping(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if payload is None:
        return {}
    ready: dict[str, Any] = {}
    for key, value in payload.items():
        if hasattr(value, "model_dump"):
            ready[key] = value.model_dump(mode="json")
        else:
            ready[key] = value
    return ready


def _expected_outputs(task_packet_id: str) -> dict[str, Any]:
    return task_packet_expected_outputs(task_packet_id)


def _review_gate_requirements() -> dict[str, Any]:
    return {
        "static_scan_required": True,
        "candidate_metadata_complete": True,
        "no_simulator_semantic_changes": True,
        "no_evaluator_loopholes": True,
        "no_hidden_seed_access": True,
        "no_hidden_cpu_sync": True,
        "side_effect_boundary": "candidate_workspace_allowlist_then_harness_copy",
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
    "PromptArtifactBundle",
    "TaskPacketArtifactBundle",
    "TaskPacketBoundaryError",
    "build_coding_task_packet",
    "write_prompt_for_selector_decision",
    "write_task_packet_for_existing_prompt",
    "write_task_packet_for_selector_decision",
]
