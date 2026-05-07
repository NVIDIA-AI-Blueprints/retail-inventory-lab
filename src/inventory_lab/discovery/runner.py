"""Phase 3 discovery runner MVP.

The runner owns offline orchestration artifacts only. It delegates simulator
construction, rollout, scoring, baselines, seed handling, and evaluator artifact
writing to :mod:`inventory_lab.discovery.evaluator`.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter
from collections.abc import Callable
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

from inventory_lab.config.discovery import DiscoveryConfig

from .artifacts import DiscoveryArtifactStore
from .combination import (
    CombinationConflictError,
    IdeaCombinationPlan,
    load_latest_combination_plan,
    plan_idea_combination,
    write_combination_plan,
)
from .evaluator import (
    DiscoveryEvaluateResult,
    load_discovery_config,
    load_seed_bundle,
    run_discover_evaluate,
)
from .experiment_tree import (
    build_experiment_tree_from_runner,
    review_experiment_tree,
    write_automated_review_report,
)
from .ideas import create_idea_record, load_idea_records, write_idea_records
from .models import IdeaRecord, SelectorDecision
from .seed_visibility import find_seed_id_leaks
from .selector import (
    EvidenceBackedSelector,
    candidate_evidence_from_runner_node,
    load_latest_selector_decision,
    write_selector_decision,
)
from .static_scan import scan_candidate_file
from .task_packets import TaskPacketArtifactBundle, write_task_packet_for_selector_decision

RunnerNodeStatus = Literal["generated", "passed", "failed"]
RunnerSourceKind = Literal["builtin", "template", "mutation"]


class RunnerNode(BaseModel):
    """One candidate node retained by the Phase 3 candidate store."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    sequence: int
    generation: int
    candidate_ref: str
    source_kind: RunnerSourceKind
    family: str
    representation: str
    policy_search_representation: str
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
    mutation_kind: str
    parent_ids: list[str]
    diversity_key: str
    hypothesis: str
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


@dataclass(frozen=True)
class Phase3ArtifactBundle:
    """Phase 3/5 idea, selector, combination, prompt, and task artifacts."""

    ideas: list[IdeaRecord]
    idea_paths: list[Path]
    selector_decision: SelectorDecision | None
    selector_decision_path: Path | None
    combination_plan: IdeaCombinationPlan | None
    combination_plan_path: Path | None
    task_packet_bundle: TaskPacketArtifactBundle | None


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
    def has_phase3_lineage(self) -> bool:
        return bool(self.idea_ids or self.selector_decision_id or self.combination_plan_id)


class CandidateMutationEngine(Protocol):
    """Pluggable source of candidate plans."""

    def make_candidate(
        self,
        *,
        sequence: int,
        discovery_config: DiscoveryConfig,
        store: CandidateStore,
        selector: DiversitySelector,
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
_POLICY_TEMPLATE_REPRESENTATIONS = (
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
)
_MUTATION_KINDS = (
    "param_mutation",
    "template_mutation",
    "config_search",
    "repair",
    "llm_edit",
)


class CandidateStore:
    """Small JSON-backed candidate store for resumable Phase 3 runs."""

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
        self.nodes = [RunnerNode(**item) for item in raw]

    def _write(self) -> None:
        payload = [node.model_dump(mode="json") for node in self.nodes]
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def upsert(self, node: RunnerNode) -> None:
        for idx, existing in enumerate(self.nodes):
            if existing.node_id == node.node_id:
                self.nodes[idx] = node
                self._write()
                return
        self.nodes.append(node)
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
    """Deterministic local mutation engine used until external LLM edits are wired."""

    def make_candidate(
        self,
        *,
        sequence: int,
        discovery_config: DiscoveryConfig,
        store: CandidateStore,
        selector: DiversitySelector,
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
                mutation_kind="seed",
                parent_ids=[],
                diversity_key=representation,
                hypothesis=hypothesis,
            )

        template_idx = sequence - len(_BUILTIN_SEEDS)
        if template_idx < len(_POLICY_TEMPLATE_REPRESENTATIONS):
            representation = _POLICY_TEMPLATE_REPRESENTATIONS[template_idx]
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

        mutation_idx = template_idx - len(_POLICY_TEMPLATE_REPRESENTATIONS)
        representations = discovery_config.candidate.representations or ["direct_policy"]
        planning_context = _candidate_planning_context_for(
            discovery_config,
            store.root,
            mutation_idx,
        )
        representation = (
            planning_context.preferred_representation
            or representations[mutation_idx % len(representations)]
        )
        mutation_kind = _planned_mutation_kind(
            base_mutation_kind=_MUTATION_KINDS[mutation_idx % len(_MUTATION_KINDS)],
            planning_context=planning_context,
        )
        parents = self._parents_for_mutation(
            store,
            selector,
            mutation_kind,
            planning_context=planning_context,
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
        )

    def _parents_for_mutation(
        self,
        store: CandidateStore,
        selector: DiversitySelector,
        mutation_kind: str,
        *,
        planning_context: CandidatePlanningContext | None = None,
    ) -> list[str]:
        if planning_context is not None and planning_context.parent_candidate_ids:
            return list(planning_context.parent_candidate_ids[:2])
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
    ) -> CandidatePlan:
        node_id = _node_id(sequence, representation, mutation_kind)
        path = store.candidates_dir / f"{node_id}.py"
        action_format = (
            "raw_representation"
            if representation in _POLICY_TEMPLATE_REPRESENTATIONS
            else "simulator_action"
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
            "hypothesis": hypothesis,
            "mdp_declaration": _candidate_mdp_declaration(),
            "allowed_imports": discovery_config.candidate.allowed_imports,
            "mutation_scope": discovery_config.candidate.mutation_scope,
            "device": _candidate_expected_device(discovery_config),
            "budgets": _candidate_budget_declaration(discovery_config),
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
            "candidate_config": {
                "action_value": action_value,
                "action_format": action_format,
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
            mutation_kind=mutation_kind,
            parent_ids=parent_ids,
            diversity_key=representation,
            hypothesis=hypothesis,
            idea_ids=tuple(idea_ids or ()),
            selector_decision_id=selector_decision_id,
            combination_plan_id=combination_plan_id,
            ablation_arm_id=ablation_arm_id,
        )


def run_discovery_runner(
    discovery_config_path: Path,
    *,
    output: Path,
    max_candidates: int = 100,
    gate_name: str | None = None,
    resume: bool = True,
    max_workers: int = 1,
    selector: DiversitySelector | None = None,
    mutation_engine: CandidateMutationEngine | None = None,
    evaluate_fn: EvaluateCandidateFn = run_discover_evaluate,
) -> DiscoveryRunnerResult:
    """Run a resumable candidate loop with optional local concurrency.

    ``max_candidates`` counts evaluated candidates. If a previous store is
    present and ``resume`` is true, already evaluated nodes are retained and only
    missing work is scheduled. ``max_workers`` controls local evaluator
    concurrency; it does not change simulator, seed, scoring, or artifact
    semantics.
    """
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")

    start = time.perf_counter()
    discovery_config = load_discovery_config(discovery_config_path)
    store = CandidateStore(output, resume=resume)
    journal = DiscoveryJournal(output / "journal.jsonl")
    active_selector = selector or DiversitySelector()
    active_mutation_engine = mutation_engine or StubMutationEngine()
    existing_evaluated = store.evaluated_count()
    gpu_visibility = _gpu_visibility_metadata()
    journal.append(
        "runner_started",
        {
            "discovery_config": str(discovery_config_path),
            "max_candidates": max_candidates,
            "gate_name": gate_name,
            "resume": resume,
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
        max_candidates=max_candidates,
        gate_name=gate_name,
        max_workers=max_workers,
        selector=active_selector,
        mutation_engine=active_mutation_engine,
        evaluate_fn=evaluate_fn,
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
    phase3_artifacts = _write_phase3_artifacts(
        discovery_config=discovery_config,
        discovery_config_path=discovery_config_path,
        run_dir=output,
        nodes=store.nodes,
        selected=selected,
        store_path=store.path,
        journal=journal,
    )
    prompt_context = build_prompt_context(discovery_config, store.nodes, selected)
    runtime_sec = time.perf_counter() - start
    throughput = _build_throughput_summary(
        discovery_config=discovery_config,
        nodes=store.nodes,
        selected=selected,
        max_candidates=max_candidates,
        existing_evaluated=existing_evaluated,
        max_workers=max_workers,
        executor_type=executor_type,
        runtime_sec=runtime_sec,
        gpu_visibility=gpu_visibility,
    )
    throughput_path = output / "throughput_summary.json"
    _write_json(throughput_path, throughput)
    summary_path = output / "run_summary.json"
    summary_payload = {
            "schema_version": 1,
            "discovery_config": str(discovery_config_path),
            "run_dir": str(output),
            "max_candidates": max_candidates,
            "evaluated_count": store.evaluated_count(),
            "passed_count": sum(1 for node in store.nodes if node.status == "passed"),
            "failed_count": sum(1 for node in store.nodes if node.status == "failed"),
            "selected_node_ids": [node.node_id for node in selected],
            "prompt_context": prompt_context,
            "experiment_tree_path": str(experiment_tree.path),
            "automated_review_path": str(automated_review_path),
            "automated_review_status": automated_review.status,
            "throughput_summary_path": str(throughput_path),
            "throughput": throughput,
            "phase3_artifacts": {
                "idea_paths": [str(path) for path in phase3_artifacts.idea_paths],
                "selected_idea_ids": (
                    phase3_artifacts.selector_decision.selected_idea_ids
                    if phase3_artifacts.selector_decision is not None
                    else []
                ),
                "selector_decision_path": (
                    str(phase3_artifacts.selector_decision_path)
                    if phase3_artifacts.selector_decision_path is not None
                    else None
                ),
                "combination_plan_path": (
                    str(phase3_artifacts.combination_plan_path)
                    if phase3_artifacts.combination_plan_path is not None
                    else None
                ),
            },
            "phase5_artifacts": {
                "task_packet_path": (
                    str(phase3_artifacts.task_packet_bundle.task_packet_path)
                    if phase3_artifacts.task_packet_bundle is not None
                    else None
                ),
                "prompt_path": (
                    str(phase3_artifacts.task_packet_bundle.prompt_path)
                    if phase3_artifacts.task_packet_bundle is not None
                    else None
                ),
                "prompt_metadata_path": (
                    str(phase3_artifacts.task_packet_bundle.prompt_metadata_path)
                    if phase3_artifacts.task_packet_bundle is not None
                    else None
                ),
            },
            "phase8_controls": _phase8_controls(
                store=store,
                max_candidates=max_candidates,
                max_workers=max_workers,
                selector_decision=phase3_artifacts.selector_decision,
            ),
            "runtime_sec": runtime_sec,
    }
    _write_json(summary_path, summary_payload)
    from inventory_lab.discovery.analysis import run_discover_analyze

    analysis_result = run_discover_analyze(output)
    summary_payload["phase8_artifacts"] = {
        "analysis_summary_path": str(analysis_result.summary_path),
        "solution_database_path": str(analysis_result.solution_database.database_path),
        "solution_database_index_path": str(analysis_result.solution_database.index_path),
        "analysis_report_paths": [
            str(path) for path in analysis_result.analysis_report_paths
        ],
    }
    _write_json(summary_path, summary_payload)
    journal.append(
        "runner_finished",
        {
            "evaluated_count": store.evaluated_count(),
            "selected_node_ids": [node.node_id for node in selected],
            "summary_path": str(summary_path),
            "throughput_summary_path": str(throughput_path),
            "selector_decision_path": (
                str(phase3_artifacts.selector_decision_path)
                if phase3_artifacts.selector_decision_path is not None
                else None
            ),
            "task_packet_path": (
                str(phase3_artifacts.task_packet_bundle.task_packet_path)
                if phase3_artifacts.task_packet_bundle is not None
                else None
            ),
            "analysis_summary_path": str(analysis_result.summary_path),
            "solution_database_path": str(analysis_result.solution_database.database_path),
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
        throughput_path=throughput_path,
        experiment_tree_path=experiment_tree.path,
        automated_review_path=automated_review_path,
        idea_paths=phase3_artifacts.idea_paths,
        selector_decision_path=phase3_artifacts.selector_decision_path,
        combination_plan_path=phase3_artifacts.combination_plan_path,
        task_packet_path=(
            phase3_artifacts.task_packet_bundle.task_packet_path
            if phase3_artifacts.task_packet_bundle is not None
            else None
        ),
        prompt_path=(
            phase3_artifacts.task_packet_bundle.prompt_path
            if phase3_artifacts.task_packet_bundle is not None
            else None
        ),
        prompt_metadata_path=(
            phase3_artifacts.task_packet_bundle.prompt_metadata_path
            if phase3_artifacts.task_packet_bundle is not None
            else None
        ),
        analysis_summary_path=analysis_result.summary_path,
        solution_database_path=analysis_result.solution_database.database_path,
        solution_database_index_path=analysis_result.solution_database.index_path,
    )


def _write_phase3_artifacts(
    *,
    discovery_config: DiscoveryConfig,
    discovery_config_path: Path,
    run_dir: Path,
    nodes: list[RunnerNode],
    selected: list[RunnerNode],
    store_path: Path,
    journal: DiscoveryJournal,
) -> Phase3ArtifactBundle:
    artifact_store = DiscoveryArtifactStore(run_dir)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    ideas = _ideas_from_selected_nodes(discovery_config, selected)
    if not ideas:
        return Phase3ArtifactBundle(
            ideas=[],
            idea_paths=[],
            selector_decision=None,
            selector_decision_path=None,
            combination_plan=None,
            combination_plan_path=None,
            task_packet_bundle=None,
        )

    idea_paths = write_idea_records(
        artifact_store,
        ideas,
        hidden_seed_ids=hidden_seed_ids,
    )
    candidates = [
        candidate_evidence_from_runner_node(node)
        for node in nodes
        if node.evaluated
    ]
    input_artifact_ids = _selector_input_artifact_ids(store_path, idea_paths, candidates)
    selector = EvidenceBackedSelector()
    decision = selector.select(
        ideas=ideas,
        candidates=candidates,
        input_artifact_ids=input_artifact_ids,
    )

    combination_plan: IdeaCombinationPlan | None = None
    combination_plan_path: Path | None = None
    selected_ideas = [idea for idea in ideas if idea.idea_id in set(decision.selected_idea_ids)]
    if len(selected_ideas) >= 2:
        try:
            combination_plan = plan_idea_combination(
                selected_ideas,
                allowed_mutation_surface=discovery_config.candidate.mutation_scope,
                created_at=decision.created_at,
            )
            combination_plan_path = write_combination_plan(
                artifact_store,
                combination_plan,
                hidden_seed_ids=hidden_seed_ids,
            )
            decision = selector.select(
                ideas=ideas,
                candidates=candidates,
                input_artifact_ids=input_artifact_ids,
                combination_plan_id=combination_plan.combination_plan_id,
                ablation_plan=combination_plan.ablation_plan,
                created_at=decision.created_at,
            )
            journal.append(
                "combination_plan_written",
                {
                    "combination_plan_id": combination_plan.combination_plan_id,
                    "idea_ids": combination_plan.idea_ids,
                    "path": str(combination_plan_path),
                },
            )
        except CombinationConflictError as exc:
            journal.append(
                "combination_plan_blocked",
                {
                    "selected_idea_ids": [idea.idea_id for idea in selected_ideas],
                    "reason": str(exc),
                },
            )

    selector_decision_path = write_selector_decision(
        artifact_store,
        decision,
        hidden_seed_ids=hidden_seed_ids,
    )
    journal.append(
        "selector_decision_written",
        {
            "selector_decision_id": decision.selector_decision_id,
            "selected_idea_ids": decision.selected_idea_ids,
            "selected_candidate_ids": decision.selected_candidate_ids,
            "path": str(selector_decision_path),
        },
    )
    task_packet_bundle = write_task_packet_for_selector_decision(
        discovery_config_path,
        run_dir=run_dir,
        selector_decision=decision,
        ideas=ideas,
    )
    journal.append(
        "task_packet_written",
        {
            "task_packet_id": task_packet_bundle.task_packet.task_packet_id,
            "task_packet_path": str(task_packet_bundle.task_packet_path),
            "prompt_path": str(task_packet_bundle.prompt_path),
            "prompt_metadata_path": str(task_packet_bundle.prompt_metadata_path),
        },
    )
    return Phase3ArtifactBundle(
        ideas=ideas,
        idea_paths=idea_paths,
        selector_decision=decision,
        selector_decision_path=selector_decision_path,
        combination_plan=combination_plan,
        combination_plan_path=combination_plan_path,
        task_packet_bundle=task_packet_bundle,
    )


def _phase8_controls(
    *,
    store: CandidateStore,
    max_candidates: int,
    max_workers: int,
    selector_decision: SelectorDecision | None,
) -> dict[str, Any]:
    """Summarize autonomous budgets and stop conditions as explicit artifacts."""
    evaluated_count = store.evaluated_count()
    pending_count = len(store.pending())
    return {
        "autonomous_budgets": {
            "max_candidates": max_candidates,
            "max_workers": max_workers,
        },
        "stop_conditions": {
            "max_candidates_reached": evaluated_count >= max_candidates,
            "pending_candidates": pending_count,
            "selector_stop_condition_status": (
                selector_decision.stop_condition_status
                if selector_decision is not None
                else "not_run"
            ),
        },
    }


def _ideas_from_selected_nodes(
    discovery_config: DiscoveryConfig,
    selected: list[RunnerNode],
) -> list[IdeaRecord]:
    created_at = datetime.now(UTC).isoformat()
    selected_nodes = selected[:4]
    idea_ids = [f"idea_{node.node_id}" for node in selected_nodes]
    ideas: list[IdeaRecord] = []
    for node, idea_id in zip(selected_nodes, idea_ids, strict=True):
        prior_evidence = [
            value
            for value in (
                node.score_path,
                node.candidate_record_path,
                node.run_dir,
            )
            if value is not None
        ]
        ideas.append(
            create_idea_record(
                idea_id=idea_id,
                created_at=created_at,
                source=node.node_id,
                mechanism=(
                    f"Explore the {node.representation} {node.mutation_kind} mechanism "
                    f"backed by candidate artifact {node.node_id}."
                ),
                expected_kpi_impact={
                    discovery_config.target.primary_metric: "decrease",
                    "observed_primary_metric": node.primary_metric,
                    "source_status": node.status,
                },
                novelty_diversity_tag=node.diversity_key,
                risk="low" if node.status == "passed" else "medium",
                mutation_surface=discovery_config.candidate.mutation_scope,
                prior_evidence_artifact_ids=prior_evidence,
                evaluation_cost_estimate={
                    "gate": "search",
                    "scenario": discovery_config.target.scenario,
                },
                compatible_idea_ids=[
                    other_id for other_id in idea_ids if other_id != idea_id
                ],
                ablation_requirements=["single_idea", "combined"],
                selector_notes=(
                    "Generated from runner-retained candidate evidence; no simulator "
                    "semantics are changed by the idea artifact."
                ),
            )
        )
    return ideas


def _selector_input_artifact_ids(
    store_path: Path,
    idea_paths: list[Path],
    candidates: list[Any],
) -> list[str]:
    ids = [str(store_path), *[str(path) for path in idea_paths]]
    for candidate in candidates:
        ids.extend(candidate.artifact_ids)
    return sorted(dict.fromkeys(ids))


def _candidate_planning_context_for(
    discovery_config: DiscoveryConfig,
    run_dir: Path,
    mutation_idx: int,
) -> CandidatePlanningContext:
    decision = load_latest_selector_decision(run_dir)
    if decision is None:
        return CandidatePlanningContext()

    combination_plan = load_latest_combination_plan(run_dir)
    ideas = {idea.idea_id: idea for idea in load_idea_records(run_dir)}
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
    context = {
        "schema_version": 1,
        "scenario": discovery_config.target.scenario,
        "primary_metric": discovery_config.target.primary_metric,
        "candidate_family": discovery_config.candidate.family,
        "representations": discovery_config.candidate.representations,
        "action_shape": discovery_config.candidate.action_shape,
        "mutation_scope": discovery_config.candidate.mutation_scope,
        "allowed_imports": discovery_config.candidate.allowed_imports,
        "visible_seed_bundles": visible_seed_bundles,
        "promotion_seed_policy": "promotion seed IDs and hidden stress scenarios are withheld",
        "evaluated_count": sum(1 for node in nodes if node.evaluated),
        "passed_count": sum(1 for node in nodes if node.status == "passed"),
        "failure_counts": dict(sorted(failure_counts.items())),
        "selected_candidates": [_prompt_candidate_summary(node) for node in selected],
        "ts1_readiness_limit": _ts1_readiness_limit(discovery_config),
    }
    text = (
        f"Scenario {discovery_config.target.scenario}; optimize mean_total_cost; "
        f"action shape {discovery_config.candidate.action_shape}; "
        f"representations {', '.join(discovery_config.candidate.representations)}. "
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
        source_kind=plan.source_kind,
        family=plan.family,
        representation=plan.representation,
        policy_search_representation=plan.policy_search_representation,
        mutation_kind=plan.mutation_kind,
        parent_ids=plan.parent_ids,
        diversity_key=plan.diversity_key,
        hypothesis=plan.hypothesis,
        idea_ids=list(plan.idea_ids),
        selector_decision_id=plan.selector_decision_id,
        combination_plan_id=plan.combination_plan_id,
        ablation_arm_id=plan.ablation_arm_id,
    )


def _node_with_result(node: RunnerNode, result: DiscoveryEvaluateResult) -> RunnerNode:
    score = result.score
    metric = score.metrics.get(score.primary_metric)
    status: RunnerNodeStatus = "passed" if score.status == "passed" else "failed"
    expected_device = (
        result.candidate_record.expected_device or result.candidate_record.budgets.device
    )
    return node.model_copy(
        update={
            "status": status,
            "primary_metric": metric,
            "failure_category": score.failure_category,
            "failure_reason": score.failure_reason,
            "evaluator_candidate_id": score.candidate_id,
            "score_path": str(result.score_path),
            "candidate_record_path": str(result.candidate_record_path),
            "run_dir": str(result.run_dir),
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
    gate_name: str | None,
    max_workers: int,
    selector: DiversitySelector,
    mutation_engine: CandidateMutationEngine,
    evaluate_fn: EvaluateCandidateFn,
) -> str:
    if max_workers == 1:
        _run_serial_evaluation_loop(
            discovery_config_path=discovery_config_path,
            discovery_config=discovery_config,
            store=store,
            journal=journal,
            max_candidates=max_candidates,
            gate_name=gate_name,
            selector=selector,
            mutation_engine=mutation_engine,
            evaluate_fn=evaluate_fn,
        )
        return "serial"

    use_process_pool = evaluate_fn is run_discover_evaluate
    executor_type = "process" if use_process_pool else "thread"
    futures: dict[Future[DiscoveryEvaluateResult], RunnerNode] = {}
    scheduled_ids: set[str] = set()
    if use_process_pool:
        pool_context = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
        )
    else:
        pool_context = ThreadPoolExecutor(max_workers=max_workers)
    with pool_context as pool:
        while store.evaluated_count() < max_candidates:
            while (
                len(futures) < max_workers
                and store.evaluated_count() + len(futures) < max_candidates
            ):
                node = _next_node_for_evaluation(
                    discovery_config=discovery_config,
                    store=store,
                    journal=journal,
                    selector=selector,
                    mutation_engine=mutation_engine,
                    scheduled_ids=scheduled_ids,
                )
                scheduled_ids.add(node.node_id)
                if use_process_pool:
                    future = pool.submit(
                        _evaluate_candidate_job,
                        discovery_config_path,
                        node.candidate_ref,
                        store.evaluation_dir(node),
                        gate_name,
                    )
                else:
                    future = pool.submit(
                        evaluate_fn,
                        discovery_config_path,
                        candidate=node.candidate_ref,
                        output=store.evaluation_dir(node),
                        gate_name=gate_name,
                    )
                futures[future] = node
                journal.append(
                    "candidate_evaluation_started",
                    {
                        "node_id": node.node_id,
                        "candidate_ref": node.candidate_ref,
                        "evaluation_dir": str(store.evaluation_dir(node)),
                    },
                )

            if not futures:
                break
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda item: futures[item].sequence):
                node = futures.pop(future)
                scheduled_ids.remove(node.node_id)
                result = future.result()
                _record_evaluation_result(store, journal, node, result)
    return executor_type


def _run_serial_evaluation_loop(
    *,
    discovery_config_path: Path,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    journal: DiscoveryJournal,
    max_candidates: int,
    gate_name: str | None,
    selector: DiversitySelector,
    mutation_engine: CandidateMutationEngine,
    evaluate_fn: EvaluateCandidateFn,
) -> None:
    scheduled_ids: set[str] = set()
    while store.evaluated_count() < max_candidates:
        node = _next_node_for_evaluation(
            discovery_config=discovery_config,
            store=store,
            journal=journal,
            selector=selector,
            mutation_engine=mutation_engine,
            scheduled_ids=scheduled_ids,
        )
        journal.append(
            "candidate_evaluation_started",
            {
                "node_id": node.node_id,
                "candidate_ref": node.candidate_ref,
                "evaluation_dir": str(store.evaluation_dir(node)),
            },
        )
        result = evaluate_fn(
            discovery_config_path,
            candidate=node.candidate_ref,
            output=store.evaluation_dir(node),
            gate_name=gate_name,
        )
        _record_evaluation_result(store, journal, node, result)


def _evaluate_candidate_job(
    discovery_config_path: Path,
    candidate: str,
    output: Path,
    gate_name: str | None,
) -> DiscoveryEvaluateResult:
    return run_discover_evaluate(
        discovery_config_path,
        candidate=candidate,
        output=output,
        gate_name=gate_name,
    )


def _record_evaluation_result(
    store: CandidateStore,
    journal: DiscoveryJournal,
    node: RunnerNode,
    result: DiscoveryEvaluateResult,
) -> None:
    evaluated_node = _node_with_result(node, result)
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


def _next_node_for_evaluation(
    *,
    discovery_config: DiscoveryConfig,
    store: CandidateStore,
    journal: DiscoveryJournal,
    selector: DiversitySelector,
    mutation_engine: CandidateMutationEngine,
    scheduled_ids: set[str],
) -> RunnerNode:
    pending = [node for node in store.pending() if node.node_id not in scheduled_ids]
    if pending:
        return sorted(pending, key=lambda candidate: candidate.sequence)[0]

    plan = mutation_engine.make_candidate(
        sequence=store.next_sequence(),
        discovery_config=discovery_config,
        store=store,
        selector=selector,
    )
    node = _node_from_plan(plan)
    store.upsert(node)
    journal.append(
        "candidate_generated",
        {
            "node_id": node.node_id,
            "candidate_ref": node.candidate_ref,
            "representation": node.representation,
            "mutation_kind": node.mutation_kind,
            "parent_ids": node.parent_ids,
        },
    )
    return node


def _build_throughput_summary(
    *,
    discovery_config: DiscoveryConfig,
    nodes: list[RunnerNode],
    selected: list[RunnerNode],
    max_candidates: int,
    existing_evaluated: int,
    max_workers: int,
    executor_type: str,
    runtime_sec: float,
    gpu_visibility: dict[str, Any],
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
        "existing_evaluated": existing_evaluated,
        "evaluated_count": len(evaluated),
        "evaluated_this_run": evaluated_this_run,
        "passed_count": len(passed),
        "failed_count": len(failed),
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
    if planning_context is not None and planning_context.has_phase3_lineage:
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
    return _candidate_budget_gate(discovery_config).budget.device


def _candidate_budget_declaration(discovery_config: DiscoveryConfig) -> dict[str, Any]:
    budget = _candidate_budget_gate(discovery_config).budget
    return {
        "timeout_sec": budget.timeout_sec,
        "memory_bytes": budget.memory_bytes,
        "device": budget.device,
    }


def _candidate_budget_gate(discovery_config: DiscoveryConfig) -> Any:
    for gate in discovery_config.gates:
        if (gate.kind or gate.name) != "static_scan":
            return gate
    return discovery_config.gates[0]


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
        "mutation_kind": node.mutation_kind,
        "primary_metric": node.primary_metric,
        "failure_category": node.failure_category,
        "parent_ids": node.parent_ids,
    }


def _ts1_readiness_limit(discovery_config: DiscoveryConfig) -> str | None:
    if discovery_config.target.scenario != "test_structure_1":
        return None
    return (
        "Phase 3 TS1 results are interface and artifact conformance checks only until "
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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "CandidateMutationEngine",
    "CandidatePlan",
    "CandidateStore",
    "DiscoveryJournal",
    "DiscoveryRunnerResult",
    "DiversitySelector",
    "Phase3ArtifactBundle",
    "RunnerNode",
    "StubMutationEngine",
    "build_experiment_tree_from_runner",
    "build_prompt_context",
    "run_discovery_runner",
]
