"""Phase 4 staged experiment-tree artifacts.

The experiment tree is an evidence ledger layered on top of the candidate store.
It references evaluator-owned score and record artifacts; it does not construct
simulators, run rollouts, redefine rewards, or approve promotion.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from inventory_lab.config.discovery import DiscoveryConfig, DiscoveryGateConfig

ExperimentNodeType = Literal[
    "viability",
    "tuning",
    "main_run",
    "ablation",
    "replication",
    "aggregation",
]
ExperimentNodeStatus = Literal[
    "planned",
    "running",
    "passed",
    "failed",
    "blocked",
    "stopped",
    "rejected",
]
ExperimentClaimType = Literal[
    "metric_improvement",
    "mechanism",
    "promotion",
    "simulator_contract",
    "other",
]
ReviewSeverity = Literal["error", "warning"]
ReviewStatus = Literal["rejected", "needs_human_review"]

_PLANNED_STATUSES = {"planned", "blocked"}
_STAGE_CHAIN: tuple[ExperimentNodeType, ...] = (
    "tuning",
    "main_run",
    "ablation",
    "replication",
    "aggregation",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class ExperimentNodeBudget(BaseModel):
    """Runtime and resource budget retained with an experiment-tree node."""

    model_config = ConfigDict(extra="forbid")

    timeout_sec: int | None = None
    memory_bytes: int | None = None
    device: str | None = None
    num_envs: int | None = None
    episode_horizon: int | None = None
    max_attempts: int | None = None

    @field_validator("timeout_sec", "num_envs", "episode_horizon", "max_attempts")
    @classmethod
    def positive_optional_int(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError(f"budget value must be positive when set, got {value}")
        return value


class ExperimentStoppingCriteria(BaseModel):
    """Structured stop rules for a staged experiment node."""

    model_config = ConfigDict(extra="forbid")

    max_failures: int | None = None
    min_replications: int | None = None
    min_ablation_nodes: int | None = None
    require_baseline_comparison: bool = True
    require_kpi_guardrails: bool = True
    max_runtime_sec: float | None = None

    @field_validator("max_failures", "min_replications", "min_ablation_nodes")
    @classmethod
    def non_negative_optional_int(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"stopping criterion must be non-negative, got {value}")
        return value

    @field_validator("max_runtime_sec")
    @classmethod
    def positive_optional_float(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError(f"max_runtime_sec must be positive when set, got {value}")
        return value


class ExperimentClaim(BaseModel):
    """One claim attached to an experiment node for automated review."""

    model_config = ConfigDict(extra="forbid")

    text: str
    claim_type: ExperimentClaimType = "other"
    supported_by_node_ids: list[str] = Field(default_factory=list)
    requires_mdp_change: bool = False

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("claim text must not be empty")
        return value


class ExperimentTreeNode(BaseModel):
    """One staged experiment-tree node.

    Nodes are artifact references and review metadata. Metrics and baseline
    comparisons are copied from evaluator score JSON when available.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    node_id: str
    node_type: ExperimentNodeType
    status: ExperimentNodeStatus = "planned"
    candidate_node_id: str
    evaluator_candidate_id: str | None = None
    candidate_ref: str | None = None
    parent_node_ids: list[str] = Field(default_factory=list)
    child_node_ids: list[str] = Field(default_factory=list)
    hypothesis: str
    command: str | None = None
    gate_name: str | None = None
    seed_split: str | None = None
    scenario: str | None = None
    budget: ExperimentNodeBudget = Field(default_factory=ExperimentNodeBudget)
    stopping_criteria: ExperimentStoppingCriteria = Field(
        default_factory=ExperimentStoppingCriteria
    )
    metrics: dict[str, float] = Field(default_factory=dict)
    baseline_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    kpi_guardrails: dict[str, Any] = Field(default_factory=dict)
    evaluation_gate_result_ids: list[str] = Field(default_factory=list)
    pareto_vector: dict[str, float] = Field(default_factory=dict)
    scoring_summary: dict[str, Any] = Field(default_factory=dict)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    runtime_sec: float | None = None
    peak_memory_bytes: int | None = None
    failure_category: str | None = None
    failure_reason: str | None = None
    claims: list[ExperimentClaim] = Field(default_factory=list)
    review_notes: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)

    @field_validator("node_id", "candidate_node_id", "hypothesis")
    @classmethod
    def required_text_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("required text fields must not be empty")
        return value


class ExperimentTreeArtifact(BaseModel):
    """Serialized experiment-tree artifact."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    nodes: list[ExperimentTreeNode] = Field(default_factory=list)


class ReviewFinding(BaseModel):
    """One automated review finding."""

    model_config = ConfigDict(extra="forbid")

    severity: ReviewSeverity
    category: str
    message: str
    candidate_node_id: str | None = None
    node_id: str | None = None


class AutomatedReviewReport(BaseModel):
    """Automated review output for an experiment tree.

    A clean report means "no automatic rejection"; it still requires human
    review for any promotion or scientific claim.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    status: ReviewStatus
    human_review_required: Literal[True] = True
    promotion_candidate_ids: list[str] = Field(default_factory=list)
    findings: list[ReviewFinding] = Field(default_factory=list)
    reviewed_node_ids: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now)


class ExperimentTreeStore:
    """JSON-backed experiment-tree store for Phase 4 staged evidence."""

    def __init__(self, root: Path, *, resume: bool = True) -> None:
        self.root = root
        self.path = root / "experiment_tree.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.nodes: list[ExperimentTreeNode] = []
        if resume and self.path.exists():
            self._load()
        elif self.path.exists():
            self._write()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            self.nodes = [ExperimentTreeNode(**item) for item in raw]
            return
        if not isinstance(raw, dict):
            raise ValueError(f"experiment tree must be a JSON object: {self.path}")
        artifact = ExperimentTreeArtifact(**raw)
        self.nodes = artifact.nodes

    def _write(self) -> None:
        self.nodes.sort(key=lambda node: (node.candidate_node_id, _node_type_rank(node.node_type)))
        artifact = ExperimentTreeArtifact(nodes=self.nodes)
        self.path.write_text(
            json.dumps(artifact.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def upsert(self, node: ExperimentTreeNode, *, replace: bool = True) -> ExperimentTreeNode:
        for idx, existing in enumerate(self.nodes):
            if existing.node_id != node.node_id:
                continue
            if not replace and existing.status not in _PLANNED_STATUSES:
                return existing
            updated = node.model_copy(
                update={
                    "created_at": existing.created_at,
                    "child_node_ids": existing.child_node_ids,
                    "updated_at": _utc_now(),
                }
            )
            self.nodes[idx] = updated
            self._write()
            return updated
        self.nodes.append(node)
        self._write()
        return node

    def get(self, node_id: str) -> ExperimentTreeNode | None:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None

    def nodes_for_candidate(
        self,
        candidate_node_id: str,
        *,
        node_type: ExperimentNodeType | None = None,
    ) -> list[ExperimentTreeNode]:
        nodes = [node for node in self.nodes if node.candidate_node_id == candidate_node_id]
        if node_type is not None:
            nodes = [node for node in nodes if node.node_type == node_type]
        return nodes

    def relink_children(self) -> None:
        children_by_parent: dict[str, list[str]] = {}
        for node in self.nodes:
            for parent in node.parent_node_ids:
                children_by_parent.setdefault(parent, []).append(node.node_id)
        self.nodes = [
            node.model_copy(
                update={
                    "child_node_ids": sorted(children_by_parent.get(node.node_id, [])),
                    "updated_at": _utc_now(),
                }
            )
            for node in self.nodes
        ]
        self._write()


def build_experiment_tree_from_runner(
    discovery_config: DiscoveryConfig,
    *,
    discovery_config_path: Path | None = None,
    root: Path,
    nodes: Iterable[Any],
    selected: Iterable[Any],
    gate_name: str | None = None,
    resume: bool = True,
    journal: Any | None = None,
) -> ExperimentTreeStore:
    """Create or update Phase 4 experiment-tree records from runner nodes."""
    store = ExperimentTreeStore(root, resume=resume)
    gate = _select_gate(discovery_config, gate_name)
    runner_nodes = list(nodes)
    selected_ids = {node.node_id for node in selected}
    if gate.seed_split == "promotion":
        stage_candidate_ids = {
            runner_node.node_id
            for runner_node in runner_nodes
            if runner_node.status == "passed"
            and _runner_score_seed_split(runner_node) == "promotion"
        }
    else:
        stage_candidate_ids = set(selected_ids)

    for runner_node in runner_nodes:
        if not getattr(runner_node, "evaluated", False):
            continue
        viability = _viability_node(discovery_config, discovery_config_path, gate, runner_node)
        store.upsert(viability, replace=True)

    for runner_node in runner_nodes:
        if runner_node.node_id not in stage_candidate_ids or runner_node.status != "passed":
            continue
        _ensure_stage_chain(store, discovery_config, discovery_config_path, gate, runner_node)

    store.relink_children()
    if journal is not None:
        journal.append(
            "experiment_tree_updated",
            {
                "tree_path": str(store.path),
                "node_count": len(store.nodes),
                "selected_node_ids": sorted(selected_ids),
            },
        )
    return store


def review_experiment_tree(
    store: ExperimentTreeStore,
    *,
    promotion_candidate_ids: Iterable[str] = (),
) -> AutomatedReviewReport:
    """Run automated Phase 4 review checks over an experiment tree."""
    promotion_ids = list(dict.fromkeys(promotion_candidate_ids))
    findings: list[ReviewFinding] = []

    for node in store.nodes:
        findings.extend(_review_claims(store, node))

    for candidate_id in promotion_ids:
        findings.extend(_review_candidate_promotion(store, candidate_id))

    status: ReviewStatus = (
        "rejected"
        if any(finding.severity == "error" for finding in findings)
        else "needs_human_review"
    )
    return AutomatedReviewReport(
        status=status,
        promotion_candidate_ids=promotion_ids,
        findings=findings,
        reviewed_node_ids=[node.node_id for node in store.nodes],
    )


def write_automated_review_report(
    root: Path,
    report: AutomatedReviewReport,
    *,
    filename: str = "automated_review.json",
) -> Path:
    """Persist an automated review report beside the experiment tree."""
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _ensure_stage_chain(
    store: ExperimentTreeStore,
    discovery_config: DiscoveryConfig,
    discovery_config_path: Path | None,
    gate: DiscoveryGateConfig,
    runner_node: Any,
) -> None:
    parent_id = _tree_node_id(runner_node.node_id, "viability")
    score_payload = _load_score_payload(getattr(runner_node, "score_path", None))
    score_seed_split = score_payload.get("seed_split")
    if not isinstance(score_seed_split, str):
        score_seed_split = None
    for node_type in _STAGE_CHAIN:
        stage_seed_split = _stage_seed_split(node_type, gate, score_seed_split=score_seed_split)
        status: ExperimentNodeStatus = "planned" if node_type == "tuning" else "blocked"
        stage_metrics: dict[str, float] = {}
        stage_comparisons: list[dict[str, Any]] = []
        stage_kpi_guardrails: dict[str, Any] = {}
        stage_pareto: dict[str, float] = {}
        stage_scoring: dict[str, Any] = {}
        stage_runtime_sec: float | None = None
        stage_peak_memory_bytes: int | None = None
        if (
            gate.seed_split == "promotion"
            and score_seed_split == "promotion"
            and getattr(runner_node, "status", None) == "passed"
            and node_type in {"replication", "aggregation"}
        ):
            status = "passed"
            gate_payloads = _load_evaluation_gate_payloads(score_payload)
            stage_metrics = _float_metrics(score_payload.get("metrics", {}))
            stage_comparisons = list(score_payload.get("baseline_comparisons", []))
            stage_pareto = _pareto_vector_from_gate_payloads(gate_payloads)
            stage_scoring = _scoring_summary_from_gate_payloads(gate_payloads)
            stage_runtime_sec = _optional_float(score_payload.get("runtime_sec"))
            stage_peak_memory_bytes = _optional_int(score_payload.get("peak_memory_bytes"))
            if any(key in stage_metrics for key in {"fill_rate", "service_level", "lost_sales"}):
                stage_kpi_guardrails = {
                    "source": "promotion_score_metrics",
                    "status": "present",
                }
        node = ExperimentTreeNode(
            node_id=_tree_node_id(runner_node.node_id, node_type),
            node_type=node_type,
            status=status,
            candidate_node_id=runner_node.node_id,
            evaluator_candidate_id=runner_node.evaluator_candidate_id,
            candidate_ref=runner_node.candidate_ref,
            parent_node_ids=[parent_id],
            hypothesis=_stage_hypothesis(node_type, runner_node),
            command=_stage_command(
                discovery_config,
                discovery_config_path,
                node_type,
                runner_node,
                gate,
                seed_split=stage_seed_split,
            ),
            gate_name=gate.name,
            seed_split=stage_seed_split,
            scenario=discovery_config.target.scenario,
            budget=_budget_from_gate(gate),
            stopping_criteria=_stopping_criteria(node_type),
            metrics=stage_metrics,
            baseline_comparisons=stage_comparisons,
            kpi_guardrails=stage_kpi_guardrails,
            pareto_vector=stage_pareto,
            scoring_summary=stage_scoring,
            artifact_paths=_runner_artifact_paths(runner_node),
            runtime_sec=stage_runtime_sec,
            peak_memory_bytes=stage_peak_memory_bytes,
        )
        store.upsert(node, replace=False)
        parent_id = node.node_id


def _viability_node(
    discovery_config: DiscoveryConfig,
    discovery_config_path: Path | None,
    gate: DiscoveryGateConfig,
    runner_node: Any,
) -> ExperimentTreeNode:
    score_payload = _load_score_payload(getattr(runner_node, "score_path", None))
    artifacts = _runner_artifact_paths(runner_node)
    if getattr(runner_node, "score_path", None) is not None:
        artifacts.setdefault("score", str(runner_node.score_path))
    gate_payloads = _load_evaluation_gate_payloads(score_payload)
    return ExperimentTreeNode(
        node_id=_tree_node_id(runner_node.node_id, "viability"),
        node_type="viability",
        status="passed" if runner_node.status == "passed" else "failed",
        candidate_node_id=runner_node.node_id,
        evaluator_candidate_id=runner_node.evaluator_candidate_id,
        candidate_ref=runner_node.candidate_ref,
        hypothesis=runner_node.hypothesis,
        command=_stage_command(
            discovery_config,
            discovery_config_path,
            "viability",
            runner_node,
            gate,
        ),
        gate_name=gate.name,
        seed_split=score_payload.get("seed_split", gate.seed_split),
        scenario=discovery_config.target.scenario,
        budget=_budget_from_gate(gate),
        stopping_criteria=_stopping_criteria("viability"),
        metrics=_float_metrics(score_payload.get("metrics", {})),
        baseline_comparisons=list(score_payload.get("baseline_comparisons", [])),
        evaluation_gate_result_ids=[
            str(payload.get("gate_result_id"))
            for payload in gate_payloads
            if isinstance(payload.get("gate_result_id"), str)
        ],
        pareto_vector=_pareto_vector_from_gate_payloads(gate_payloads),
        scoring_summary=_scoring_summary_from_gate_payloads(gate_payloads),
        artifact_paths=artifacts,
        runtime_sec=_optional_float(score_payload.get("runtime_sec")),
        peak_memory_bytes=_optional_int(score_payload.get("peak_memory_bytes")),
        failure_category=runner_node.failure_category,
        failure_reason=runner_node.failure_reason,
    )


def _review_claims(store: ExperimentTreeStore, node: ExperimentTreeNode) -> list[ReviewFinding]:
    findings: list[ReviewFinding] = []
    for claim in node.claims:
        if claim.requires_mdp_change:
            findings.append(
                ReviewFinding(
                    severity="error",
                    category="contract_unsafe_claim",
                    node_id=node.node_id,
                    candidate_node_id=node.candidate_node_id,
                    message=(
                        "claim requires an MDP or simulator-semantics change; "
                        "that is a modeling proposal, not an automated promotion"
                    ),
                )
            )
        missing_support: list[str] = []
        for support_id in claim.supported_by_node_ids:
            support = store.get(support_id)
            if support is None or support.status != "passed":
                missing_support.append(support_id)
        if claim.claim_type in {"metric_improvement", "mechanism", "promotion"} and (
            not claim.supported_by_node_ids or missing_support
        ):
            findings.append(
                ReviewFinding(
                    severity="error",
                    category="unsupported_claim",
                    node_id=node.node_id,
                    candidate_node_id=node.candidate_node_id,
                    message=(
                        f"{claim.claim_type} claim lacks passed supporting nodes: "
                        f"{missing_support or claim.supported_by_node_ids}"
                    ),
                )
            )
    return findings


def _review_candidate_promotion(
    store: ExperimentTreeStore,
    candidate_node_id: str,
) -> list[ReviewFinding]:
    findings: list[ReviewFinding] = []

    def passed(node_type: ExperimentNodeType) -> list[ExperimentTreeNode]:
        return [
            node
            for node in store.nodes_for_candidate(candidate_node_id, node_type=node_type)
            if node.status == "passed"
        ]

    required: dict[ExperimentNodeType, str] = {
        "viability": "missing_viability",
        "main_run": "missing_main_run",
        "ablation": "missing_ablation",
        "replication": "missing_replication",
        "aggregation": "missing_aggregation",
    }
    for node_type, category in required.items():
        if passed(node_type):
            continue
        findings.append(
            ReviewFinding(
                severity="error",
                category=category,
                candidate_node_id=candidate_node_id,
                message=f"candidate lacks passed {node_type} evidence required for promotion",
            )
        )

    aggregate_nodes = passed("aggregation")
    if aggregate_nodes:
        invalid_seed_splits = sorted(
            {
                node.seed_split
                for node in aggregate_nodes
                if node.seed_split not in (None, "validation", "promotion")
            }
        )
        if invalid_seed_splits:
            findings.append(
                ReviewFinding(
                    severity="error",
                    category="invalid_promotion_seed_split",
                    candidate_node_id=candidate_node_id,
                    message=(
                        "promotion-evidence aggregation nodes must use validation or "
                        f"promotion seed splits, got {invalid_seed_splits}"
                    ),
                )
            )
        if not any(node.baseline_comparisons for node in aggregate_nodes):
            findings.append(
                ReviewFinding(
                    severity="error",
                    category="missing_baseline_comparison",
                    candidate_node_id=candidate_node_id,
                    message="promotion evidence must include baseline comparison artifacts",
                )
            )
        if not any(_has_trivial_baseline_comparison(node) for node in aggregate_nodes):
            findings.append(
                ReviewFinding(
                    severity="error",
                    category="missing_trivial_baseline_comparison",
                    candidate_node_id=candidate_node_id,
                    message=(
                        "promotion evidence must include comparison against a trivial "
                        "policy such as no-order"
                    ),
                )
            )
        if not any("mean_total_cost" in node.metrics for node in aggregate_nodes):
            findings.append(
                ReviewFinding(
                    severity="error",
                    category="missing_primary_metric",
                    candidate_node_id=candidate_node_id,
                    message="promotion evidence must include original mean_total_cost",
                )
            )

    return findings


def _has_trivial_baseline_comparison(node: ExperimentTreeNode) -> bool:
    for comparison in node.baseline_comparisons:
        baseline_id = str(comparison.get("baseline_id", "")).lower()
        if "trivial" in baseline_id or "no_order" in baseline_id or "no-order" in baseline_id:
            return True
    return False


def _select_gate(config: DiscoveryConfig, gate_name: str | None) -> DiscoveryGateConfig:
    if gate_name is not None:
        for gate in config.gates:
            if gate.name == gate_name:
                return gate
        raise ValueError(f"unknown discovery gate {gate_name!r}")
    non_static = [gate for gate in config.gates if gate.name != "static_scan"]
    search_gates = [gate for gate in non_static if gate.seed_split == "search"]
    if search_gates:
        return search_gates[-1]
    visible_gates = [
        gate for gate in non_static if gate.seed_split in config.seeds.candidate_visible_splits
    ]
    if visible_gates:
        return visible_gates[-1]
    if non_static:
        return non_static[-1]
    return config.gates[-1]


def _tree_node_id(candidate_node_id: str, node_type: ExperimentNodeType) -> str:
    return f"exp_{node_type}_{candidate_node_id}"


def _node_type_rank(node_type: ExperimentNodeType) -> int:
    order = ["viability", *_STAGE_CHAIN]
    return order.index(node_type)


def _budget_from_gate(gate: DiscoveryGateConfig) -> ExperimentNodeBudget:
    return ExperimentNodeBudget(
        timeout_sec=gate.budget.timeout_sec,
        memory_bytes=gate.budget.memory_bytes,
        device=gate.budget.device,
        num_envs=gate.budget.num_envs,
        episode_horizon=gate.budget.episode_horizon,
        max_attempts=1,
    )


def _stopping_criteria(node_type: ExperimentNodeType) -> ExperimentStoppingCriteria:
    if node_type == "replication":
        return ExperimentStoppingCriteria(min_replications=1, max_failures=1)
    if node_type == "aggregation":
        return ExperimentStoppingCriteria(
            min_replications=1,
            min_ablation_nodes=1,
            require_baseline_comparison=True,
            require_kpi_guardrails=True,
        )
    return ExperimentStoppingCriteria(max_failures=1)


def _stage_hypothesis(node_type: ExperimentNodeType, runner_node: Any) -> str:
    if node_type == "tuning":
        return f"Tune candidate-local parameters for {runner_node.node_id}."
    if node_type == "main_run":
        return f"Run full configured evaluation for {runner_node.node_id}."
    if node_type == "ablation":
        return f"Ablate claimed mechanism for {runner_node.node_id}."
    if node_type == "replication":
        return f"Replicate {runner_node.node_id} on independent validation seeds."
    if node_type == "aggregation":
        return f"Aggregate staged evidence for {runner_node.node_id}."
    return runner_node.hypothesis


def _stage_seed_split(
    node_type: ExperimentNodeType,
    gate: DiscoveryGateConfig,
    *,
    score_seed_split: str | None = None,
) -> str:
    if node_type in {"replication", "aggregation"}:
        if score_seed_split == "promotion":
            return "promotion"
        return "validation"
    return gate.seed_split


def _stage_command(
    discovery_config: DiscoveryConfig,
    discovery_config_path: Path | None,
    node_type: ExperimentNodeType,
    runner_node: Any,
    gate: DiscoveryGateConfig,
    seed_split: str | None = None,
) -> str:
    node_config_path = getattr(runner_node, "discovery_config_path", None)
    config_ref = (
        str(node_config_path)
        if isinstance(node_config_path, str) and node_config_path.strip()
        else str(discovery_config_path)
        if discovery_config_path is not None
        else discovery_config.name
    )
    single_gate = " --single-gate" if seed_split == "promotion" else ""
    if node_type == "aggregation":
        return f"inventory-lab discover-run {config_ref} --resume --gate {gate.name}{single_gate}"
    candidate_ref = getattr(runner_node, "candidate_ref", "<candidate>")
    return (
        f"inventory-lab discover-evaluate {config_ref} --candidate {candidate_ref} "
        f"--gate {gate.name}{single_gate}"
    )


def _runner_artifact_paths(runner_node: Any) -> dict[str, str]:
    paths: dict[str, str] = {}
    for key in ("score_path", "candidate_record_path", "run_dir"):
        value = getattr(runner_node, key, None)
        if value is not None:
            paths[key.removesuffix("_path")] = str(value)
    return paths


def _runner_score_seed_split(runner_node: Any) -> str | None:
    score_payload = _load_score_payload(getattr(runner_node, "score_path", None))
    value = score_payload.get("seed_split")
    return value if isinstance(value, str) else None


def _load_score_payload(score_path: str | Path | None) -> dict[str, Any]:
    if score_path is None:
        return {}
    path = Path(score_path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    return raw


def _load_evaluation_gate_payloads(score_payload: dict[str, Any]) -> list[dict[str, Any]]:
    artifacts = score_payload.get("artifacts", {})
    if not isinstance(artifacts, dict):
        return []
    paths = []
    for key, value in artifacts.items():
        if not str(key).startswith("evaluation_gate_result"):
            continue
        if isinstance(value, str):
            paths.append(Path(value))
    payloads: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for path in paths:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            payloads.append(raw)
    return payloads


def _pareto_vector_from_gate_payloads(payloads: list[dict[str, Any]]) -> dict[str, float]:
    for payload in reversed(payloads):
        raw = payload.get("pareto_vector")
        if isinstance(raw, dict):
            return _float_metrics(raw)
    return {}


def _scoring_summary_from_gate_payloads(payloads: list[dict[str, Any]]) -> dict[str, Any]:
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


def _float_metrics(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    metrics: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, int | float):
            metrics[str(key)] = float(value)
    return metrics


def _optional_float(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    return None


__all__ = [
    "AutomatedReviewReport",
    "ExperimentClaim",
    "ExperimentNodeBudget",
    "ExperimentNodeStatus",
    "ExperimentNodeType",
    "ExperimentStoppingCriteria",
    "ExperimentTreeArtifact",
    "ExperimentTreeNode",
    "ExperimentTreeStore",
    "ReviewFinding",
    "ReviewStatus",
    "build_experiment_tree_from_runner",
    "review_experiment_tree",
    "write_automated_review_report",
]
