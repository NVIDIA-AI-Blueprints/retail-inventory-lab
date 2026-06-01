"""Standalone candidate-planning artifact workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig

from .agent_runtime import (
    AgentWorkflowExecutionResult,
    AgentWorkflowExecutorProtocol,
    resolve_agent_workflow_config_path,
)
from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .combination import (
    IdeaCombinationPlan,
    load_latest_combination_plan,
)
from .context_pack import (
    DiscoveryContextPackBuildResult,
    build_and_write_context_pack,
    validate_context_pack_hash,
)
from .deep_agents_runner import DeepAgentsWorkflowExecutor
from .evaluator import load_discovery_config, load_seed_bundle
from .evidence_memory import CandidateEvidenceMemory, CandidateEvidencePackBuildResult
from .ideas import IdeaCatalog, IdeaCatalogEntry, IdeaCatalogSelection
from .models import CodingTaskPacket, DiscoveryContextPack, IdeaRecord, SelectorDecision
from .runner import CandidateStore
from .selector import load_latest_selector_decision
from .task_packets import TaskPacketArtifactBundle


@dataclass(frozen=True)
class DiscoveryPlanCandidatesResult:
    """Returned by ``discover-plan-candidates`` after agent workflow planning."""

    run_dir: Path
    ideas: list[IdeaRecord]
    selector_decision: SelectorDecision
    selector_decision_path: Path
    combination_plan: IdeaCombinationPlan | None
    combination_plan_path: Path | None
    task_packet_bundle: TaskPacketArtifactBundle | None
    agent_result: AgentWorkflowExecutionResult
    task_packet_bundles: list[TaskPacketArtifactBundle] = field(default_factory=list)
    interactive_selection_path: Path | None = None
    idea_catalog_budget_report: dict[str, Any] | None = None
    candidate_evidence_pack_path: Path | None = None
    candidate_evidence_pack_artifact_id: str | None = None
    candidate_evidence_budget_report: dict[str, Any] | None = None
    context_pack_path: Path | None = None
    context_pack_artifact_id: str | None = None
    context_pack_id: str | None = None
    context_pack_hash: str | None = None
    context_pack_budget_report: dict[str, Any] | None = None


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
    agent_workflow_config: Path | None = None,
    agent_executor: AgentWorkflowExecutorProtocol | None = None,
) -> DiscoveryPlanCandidatesResult:
    """Run the agent workflow and read selector, prompt, and task-packet artifacts.

    ``candidate_budget`` is the requested task-packet materialization count for
    this planning slice. Runner candidate evaluation budgets remain owned by
    ``discover-run``.
    """
    if idea_budget <= 0 or candidate_budget <= 0:
        raise ValueError("idea_budget and candidate_budget must be positive")

    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    store = DiscoveryArtifactStore(run_dir)
    if interactive and not idea_ids:
        raise ValueError("interactive planning requires explicit idea_ids")
    idea_selection = _selected_ideas(
        run_dir,
        idea_ids,
        idea_budget=idea_budget,
        context_budget=discovery_config.context_budgets.get("idea_catalog"),
    )
    candidate_evidence = _candidate_evidence_pack(
        run_dir,
        discovery_config=discovery_config,
        hidden_seed_ids=hidden_seed_ids,
    )
    context_pack = _context_pack(
        run_dir,
        idea_selection=idea_selection,
        candidate_evidence=candidate_evidence,
        discovery_config=discovery_config,
        hidden_seed_ids=hidden_seed_ids,
    )
    input_artifact_ids = _input_artifact_ids(context_pack)
    executor = agent_executor or DeepAgentsWorkflowExecutor()
    workflow_config = resolve_agent_workflow_config_path(agent_workflow_config) or Path(
        "configs/discovery/deep_agents/plan_candidates.yaml"
    )
    previous_task_packet_paths = _existing_task_packet_paths(run_dir)
    agent_result = executor.run(
        workflow_config,
        run_dir=run_dir,
        input_artifact_ids=input_artifact_ids or [str(discovery_config_path)],
        output_artifact_ids=[
            "selector/latest",
            "prompts/latest",
            "task_packets/latest",
            "agent_trace",
        ],
        proposed_command_or_task="discover-plan-candidates",
        hidden_seed_ids=hidden_seed_ids,
        workflow_input={
            "discovery_config_path": str(discovery_config_path),
            "context_pack_artifact_id": context_pack.context_pack_artifact_id,
            "context_pack_id": context_pack.context_pack.context_pack_id,
            "context_pack_hash": context_pack.context_pack.context_pack_hash,
            "context_pack_path": context_pack.context_pack_artifact_id,
            "idea_ids": [entry.idea_id for entry in context_pack.context_pack.idea_catalog],
            "idea_budget": idea_budget,
            "candidate_budget": candidate_budget,
            "task_packet_materialization_count": candidate_budget,
            "combine": combine,
            "interactive": interactive,
            "user_preference_tags": user_preference_tags or [],
            "baseline_pack": str(baseline_pack) if baseline_pack is not None else None,
            "idea_catalog_budget_report": idea_selection.budget_report,
            "context_pack_budget_report": context_pack.budget_report,
        },
    )
    _validate_agent_context_pack_citations(agent_result, context_pack)
    decision = _require_agent_selector_decision(run_dir, agent_result.agent_runtime)
    selected_entries = _hydrate_selected_idea_entries(
        run_dir,
        decision,
        context_pack.context_pack,
        context_budget=discovery_config.context_budgets.get("idea_catalog"),
    )
    ideas = [entry.idea for entry in selected_entries]
    _validate_selected_ideas_exist(ideas, decision)
    combination_plan = load_latest_combination_plan(run_dir)
    combination_plan_path = _combination_plan_path(run_dir, combination_plan)
    selector_decision_path = run_dir / "selector" / f"{decision.selector_decision_id}.json"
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
    task_packet_bundles = _load_materialized_task_packet_bundles(
        run_dir,
        previous_paths=previous_task_packet_paths,
        max_count=candidate_budget,
    )
    task_packet_bundle = task_packet_bundles[-1] if task_packet_bundles else None
    return DiscoveryPlanCandidatesResult(
        run_dir=run_dir,
        ideas=ideas,
        selector_decision=decision,
        selector_decision_path=selector_decision_path,
        combination_plan=combination_plan,
        combination_plan_path=combination_plan_path,
        task_packet_bundle=task_packet_bundle,
        task_packet_bundles=task_packet_bundles,
        interactive_selection_path=interactive_selection_path,
        idea_catalog_budget_report=idea_selection.budget_report,
        agent_result=agent_result,
        candidate_evidence_pack_path=candidate_evidence.evidence_pack_path,
        candidate_evidence_pack_artifact_id=candidate_evidence.evidence_pack_artifact_id,
        candidate_evidence_budget_report=candidate_evidence.budget_report,
        context_pack_path=context_pack.context_pack_path,
        context_pack_artifact_id=context_pack.context_pack_artifact_id,
        context_pack_id=context_pack.context_pack.context_pack_id,
        context_pack_hash=context_pack.context_pack.context_pack_hash,
        context_pack_budget_report=context_pack.budget_report,
    )


def _selected_ideas(
    run_dir: Path,
    idea_ids: list[str] | None,
    *,
    idea_budget: int,
    context_budget: Any | None,
) -> IdeaCatalogSelection:
    catalog = IdeaCatalog(run_dir)
    if idea_ids:
        selection = catalog.records_for_ids(
            idea_ids,
            max_items=idea_budget,
            budget=context_budget,
        )
    else:
        selection = catalog.active_selection(
            max_items=idea_budget,
            budget=context_budget,
        )
    if not selection.entries:
        raise ValueError(f"no active ideas found in live index under {run_dir / 'ideas'}")
    return selection


def _candidate_evidence_pack(
    run_dir: Path,
    *,
    discovery_config: Any,
    hidden_seed_ids: list[int],
) -> CandidateEvidencePackBuildResult:
    store_path = run_dir / "candidate_store.json"
    nodes = [] if not store_path.exists() else list(CandidateStore(run_dir, resume=True).nodes)
    budget = discovery_config.context_budgets.get("candidate_evidence") or (
        DiscoveryContextBudgetConfig(
            max_items=32,
            max_chars_per_item=1500,
            max_total_chars=20000,
            max_bytes=96 * 1024,
        )
    )
    memory = CandidateEvidenceMemory(
        budget=budget,
        candidate_visible_seed_splits=discovery_config.seeds.candidate_visible_splits,
    )
    return memory.build_and_write(
        run_dir=run_dir,
        nodes=nodes,
        hidden_seed_ids=hidden_seed_ids,
    )


def _context_pack(
    run_dir: Path,
    *,
    idea_selection: IdeaCatalogSelection,
    candidate_evidence: CandidateEvidencePackBuildResult,
    discovery_config: Any,
    hidden_seed_ids: list[int],
) -> DiscoveryContextPackBuildResult:
    idea_budget = discovery_config.context_budgets.get("idea_catalog") or (
        DiscoveryContextBudgetConfig(
            max_items=24,
            max_chars_per_item=1200,
            max_total_chars=12000,
            max_bytes=64 * 1024,
        )
    )
    candidate_budget = discovery_config.context_budgets.get("candidate_evidence") or (
        DiscoveryContextBudgetConfig(
            max_items=32,
            max_chars_per_item=1500,
            max_total_chars=20000,
            max_bytes=96 * 1024,
        )
    )
    return build_and_write_context_pack(
        run_dir=run_dir,
        idea_selection=idea_selection,
        candidate_evidence=candidate_evidence,
        idea_budget=idea_budget,
        candidate_evidence_budget=candidate_budget,
        hidden_seed_ids=hidden_seed_ids,
    )


def _input_artifact_ids(context_pack: DiscoveryContextPackBuildResult) -> list[str]:
    return [context_pack.context_pack_artifact_id]


def _validate_agent_context_pack_citations(
    agent_result: AgentWorkflowExecutionResult,
    context_pack: DiscoveryContextPackBuildResult,
) -> None:
    expected_id = context_pack.context_pack.context_pack_id
    expected_hash = context_pack.context_pack.context_pack_hash
    for trace in agent_result.traces:
        if context_pack.context_pack_artifact_id not in trace.input_artifact_ids:
            raise ValueError(
                f"agent plan trace did not cite the context pack input artifact: {trace.trace_id}"
            )
        if trace.telemetry.get("context_pack_id") != expected_id:
            raise ValueError(f"agent plan trace did not cite context_pack_id: {trace.trace_id}")
        if trace.telemetry.get("context_pack_hash") != expected_hash:
            raise ValueError(f"agent plan trace did not cite context_pack_hash: {trace.trace_id}")


def _hydrate_selected_idea_entries(
    run_dir: Path,
    decision: SelectorDecision,
    context_pack: DiscoveryContextPack,
    *,
    context_budget: Any | None,
) -> list[IdeaCatalogEntry]:
    validate_context_pack_hash(context_pack)
    catalog_by_id = {entry.idea_id: entry for entry in context_pack.idea_catalog}
    missing_from_pack = sorted(
        idea_id for idea_id in decision.selected_idea_ids if idea_id not in catalog_by_id
    )
    if missing_from_pack:
        raise ValueError(
            "agent selector decision references idea IDs outside the context pack: "
            f"{missing_from_pack}"
        )
    selection = IdeaCatalog(run_dir).records_for_ids(
        decision.selected_idea_ids,
        max_items=max(1, len(decision.selected_idea_ids)),
        budget=context_budget,
    )
    for entry in selection.entries:
        packed = catalog_by_id[entry.idea_id]
        mismatches: list[str] = []
        if entry.relative_path.as_posix() != packed.full_record_path:
            mismatches.append("full_record_path")
        if entry.full_record_hash != packed.full_record_hash:
            mismatches.append("full_record_hash")
        if entry.compact_summary_hash != packed.compact_summary_hash:
            mismatches.append("compact_summary_hash")
        if mismatches:
            raise ValueError(
                f"live idea index no longer matches context pack for {entry.idea_id}: {mismatches}"
            )
    return selection.entries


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


def _require_agent_selector_decision(run_dir: Path, agent_runtime: str) -> SelectorDecision:
    decision = load_latest_selector_decision(run_dir)
    if decision is None:
        raise ValueError(f"{agent_runtime} plan workflow succeeded without a SelectorDecision")
    return decision


def _validate_selected_ideas_exist(
    ideas: list[IdeaRecord],
    decision: SelectorDecision,
) -> None:
    available = {idea.idea_id for idea in ideas}
    missing = sorted(set(decision.selected_idea_ids) - available)
    if missing:
        raise ValueError(f"agent selector decision references missing idea IDs: {missing}")


def _combination_plan_path(
    run_dir: Path,
    combination_plan: IdeaCombinationPlan | None,
) -> Path | None:
    if combination_plan is None:
        return None
    path = run_dir / "combinations" / f"{combination_plan.combination_plan_id}.json"
    return path if path.exists() else None


def _existing_task_packet_paths(run_dir: Path) -> set[Path]:
    return {path.resolve() for path in (run_dir / "task_packets").glob("task_*.json")}


def _load_latest_task_packet_bundle(run_dir: Path) -> TaskPacketArtifactBundle:
    return _load_materialized_task_packet_bundles(
        run_dir,
        previous_paths=set(),
        max_count=1,
    )[-1]


def _load_materialized_task_packet_bundles(
    run_dir: Path,
    *,
    previous_paths: set[Path],
    max_count: int,
) -> list[TaskPacketArtifactBundle]:
    task_packet_dir = run_dir / "task_packets"
    task_packet_paths = sorted(task_packet_dir.glob("task_*.json"))
    if not task_packet_paths:
        raise ValueError("agent plan workflow succeeded without a CodingTaskPacket")
    new_paths = [path for path in task_packet_paths if path.resolve() not in previous_paths]
    selected_paths = new_paths if new_paths else task_packet_paths
    selected_paths = sorted(
        selected_paths,
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    selected_paths = selected_paths[-max_count:]
    return [_load_task_packet_bundle(run_dir, path) for path in selected_paths]


def _load_task_packet_bundle(run_dir: Path, task_packet_path: Path) -> TaskPacketArtifactBundle:
    task_packet = read_json_artifact(task_packet_path, CodingTaskPacket)
    prompt_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
    prompt_metadata_path = run_dir / "prompts" / f"{task_packet.prompt_id}.json"
    if not prompt_path.exists() or not prompt_metadata_path.exists():
        raise ValueError("agent plan workflow succeeded without prompt artifacts")
    return TaskPacketArtifactBundle(
        task_packet=task_packet,
        task_packet_path=task_packet_path,
        prompt_path=prompt_path,
        prompt_metadata_path=prompt_metadata_path,
    )


__all__ = [
    "DiscoveryPlanCandidatesResult",
    "run_discover_plan_candidates",
]
