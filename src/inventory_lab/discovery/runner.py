"""Phase 3 discovery runner MVP.

The runner owns offline orchestration artifacts only. It delegates simulator
construction, rollout, scoring, baselines, seed handling, and evaluator artifact
writing to :mod:`inventory_lab.discovery.evaluator`.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from inventory_lab.config.discovery import DiscoveryConfig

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
from .seed_visibility import find_seed_id_leaks
from .static_scan import scan_candidate_file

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
    experiment_tree_path: Path
    automated_review_path: Path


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
        representation = representations[mutation_idx % len(representations)]
        mutation_kind = _MUTATION_KINDS[mutation_idx % len(_MUTATION_KINDS)]
        parents = self._parents_for_mutation(store, selector, mutation_kind)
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
            hypothesis=_mutation_hypothesis(mutation_kind, representation),
        )

    def _parents_for_mutation(
        self,
        store: CandidateStore,
        selector: DiversitySelector,
        mutation_kind: str,
    ) -> list[str]:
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
            "allowed_imports": discovery_config.candidate.allowed_imports,
            "mutation_scope": discovery_config.candidate.mutation_scope,
            "lineage": {"parent_ids": parent_ids, "mutation_kind": mutation_kind},
            "candidate_config": {
                "action_value": action_value,
                "action_format": action_format,
                "mutation_kind": mutation_kind,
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
        )


def run_discovery_runner(
    discovery_config_path: Path,
    *,
    output: Path,
    max_candidates: int = 100,
    gate_name: str | None = None,
    resume: bool = True,
    selector: DiversitySelector | None = None,
    mutation_engine: CandidateMutationEngine | None = None,
    evaluate_fn: EvaluateCandidateFn = run_discover_evaluate,
) -> DiscoveryRunnerResult:
    """Run a resumable Phase 3 candidate loop.

    ``max_candidates`` counts evaluated candidates. If a previous store is
    present and ``resume`` is true, already evaluated nodes are retained and only
    missing work is scheduled.
    """
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")

    start = time.perf_counter()
    discovery_config = load_discovery_config(discovery_config_path)
    store = CandidateStore(output, resume=resume)
    journal = DiscoveryJournal(output / "journal.jsonl")
    active_selector = selector or DiversitySelector()
    active_mutation_engine = mutation_engine or StubMutationEngine()
    journal.append(
        "runner_started",
        {
            "discovery_config": str(discovery_config_path),
            "max_candidates": max_candidates,
            "gate_name": gate_name,
            "resume": resume,
            "existing_evaluated": store.evaluated_count(),
        },
    )

    while store.evaluated_count() < max_candidates:
        pending = store.pending()
        if pending:
            node = sorted(pending, key=lambda candidate: candidate.sequence)[0]
        else:
            plan = active_mutation_engine.make_candidate(
                sequence=store.next_sequence(),
                discovery_config=discovery_config,
                store=store,
                selector=active_selector,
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

        result = evaluate_fn(
            discovery_config_path,
            candidate=node.candidate_ref,
            output=store.evaluation_dir(node),
            gate_name=gate_name,
        )
        node = _node_with_result(node, result)
        store.upsert(node)
        journal.append(
            "candidate_evaluated",
            {
                "node_id": node.node_id,
                "status": node.status,
                "primary_metric": node.primary_metric,
                "failure_category": node.failure_category,
                "score_path": node.score_path,
            },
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
    prompt_context = build_prompt_context(discovery_config, store.nodes, selected)
    summary_path = output / "run_summary.json"
    _write_json(
        summary_path,
        {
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
            "runtime_sec": time.perf_counter() - start,
        },
    )
    journal.append(
        "runner_finished",
        {
            "evaluated_count": store.evaluated_count(),
            "selected_node_ids": [node.node_id for node in selected],
            "summary_path": str(summary_path),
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
        experiment_tree_path=experiment_tree.path,
        automated_review_path=automated_review_path,
    )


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
    )


def _node_with_result(node: RunnerNode, result: DiscoveryEvaluateResult) -> RunnerNode:
    score = result.score
    metric = score.metrics.get(score.primary_metric)
    status: RunnerNodeStatus = "passed" if score.status == "passed" else "failed"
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
        }
    )


def _node_rank_key(node: RunnerNode) -> tuple[int, float, int]:
    status_rank = 0 if node.status == "passed" else 1
    metric = node.primary_metric if node.primary_metric is not None else float("inf")
    return (status_rank, metric, node.sequence)


def _node_id(sequence: int, representation: str, mutation_kind: str) -> str:
    slug = f"{representation}_{mutation_kind}".replace("-", "_").replace(":", "_")
    digest = hashlib.sha256(f"{sequence}:{slug}".encode()).hexdigest()[:8]
    return f"cand_{sequence:04d}_{slug}_{digest}"


def _mutation_hypothesis(mutation_kind: str, representation: str) -> str:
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
    "RunnerNode",
    "StubMutationEngine",
    "build_experiment_tree_from_runner",
    "build_prompt_context",
    "run_discovery_runner",
]
