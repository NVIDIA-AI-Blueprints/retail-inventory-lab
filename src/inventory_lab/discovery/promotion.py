"""Phase 5 champion promotion package generation.

Promotion packages are review artifacts built from evaluator and experiment-tree
outputs. They do not construct simulators, run rollouts, approve candidates, or
change inventory semantics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.experiment_tree import (
    AutomatedReviewReport,
    ExperimentTreeNode,
    ExperimentTreeStore,
    review_experiment_tree,
)
from inventory_lab.discovery.models import CandidateRecord
from inventory_lab.discovery.nat_runner import (
    NatWorkflowExecutionResult,
    NatWorkflowExecutor,
    NatWorkflowExecutorProtocol,
)
from inventory_lab.discovery.runner import CandidateStore, RunnerNode
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks

PromotionStatus = Literal["blocked", "needs_human_review"]

_NODE_TYPE_RANK = {
    "viability": 0,
    "tuning": 1,
    "main_run": 2,
    "ablation": 3,
    "replication": 4,
    "aggregation": 5,
}
_DEFAULT_VALIDATION_COMMANDS = (
    'uv run python -m pytest -m "not gpu and not slow"',
    "uv run python -m ruff check src/ tests/",
)
_TRIVIAL_BASELINE_MARKERS = ("trivial", "no_order", "no-order")


class PromotionFinding(BaseModel):
    """Phase 5 promotion-specific gate finding."""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    category: str
    message: str


class PromotionEvidenceNode(BaseModel):
    """Review-facing summary of one experiment-tree evidence node."""

    model_config = ConfigDict(extra="forbid")

    node_id: str
    node_type: str
    status: str
    gate_name: str | None = None
    seed_split: str | None = None
    scenario: str | None = None
    command: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    baseline_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    kpi_guardrails: dict[str, Any] = Field(default_factory=dict)
    runtime_sec: float | None = None
    peak_memory_bytes: int | None = None
    failure_category: str | None = None
    failure_reason: str | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)


class ChampionPromotionArtifact(BaseModel):
    """Review JSON written beside the champion PR body draft."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    status: PromotionStatus
    human_review_required: Literal[True] = True
    human_decision_required: Literal[True] = True
    approval_authority: Literal["explicit_human_decision_only"] = (
        "explicit_human_decision_only"
    )
    automation_approval_allowed: Literal[False] = False
    candidate_node_id: str
    evaluator_candidate_id: str | None = None
    run_dir: str
    output_dir: str
    algorithm_summary: dict[str, Any]
    mdp_effects: dict[str, Any]
    seed_policy: dict[str, Any]
    kpi_decomposition: dict[str, float]
    baseline_comparisons: list[dict[str, Any]]
    runtime_memory: dict[str, Any]
    evidence: list[PromotionEvidenceNode]
    validation_commands: list[str]
    failure_modes: list[str]
    risks: list[str]
    promotion_findings: list[PromotionFinding] = Field(default_factory=list)
    automated_review: dict[str, Any]
    source_artifacts: dict[str, str]

    @model_validator(mode="after")
    def review_package_cannot_approve_or_hide_errors(self) -> ChampionPromotionArtifact:
        if self.status == "needs_human_review" and any(
            finding.severity == "error" for finding in self.promotion_findings
        ):
            raise ValueError(
                "needs_human_review packages cannot contain error promotion findings"
            )
        return self


@dataclass(frozen=True)
class ChampionPromotionResult:
    """Returned by :func:`build_champion_promotion_package`."""

    run_dir: Path
    output_dir: Path
    review_artifact_path: Path
    pr_body_path: Path
    artifact: ChampionPromotionArtifact
    nat_result: NatWorkflowExecutionResult | None = None


def build_champion_promotion_package(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output: Path | None = None,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
    nat_workflow_config: Path | None = None,
    nat_executor: NatWorkflowExecutorProtocol | None = None,
) -> ChampionPromotionResult:
    """Run mandatory NAT promotion drafting and load output artifacts.

    The NAT-produced package is evidence-only. A successful status means the
    package is ready for human review, not approved for merge.
    """
    run_dir = Path(run_dir)
    output_dir = Path(output) if output is not None else run_dir / candidate_node_id
    _validate_promotion_inputs(run_dir, candidate_node_id)
    hidden_seed_ids = _promotion_seed_ids(run_dir)
    review_artifact_path = output_dir / "champion_review.json"
    pr_body_path = output_dir / "champion_pr.md"
    executor = nat_executor or NatWorkflowExecutor()
    nat_result = executor.run(
        nat_workflow_config or Path("configs/discovery/nat/promote.yaml"),
        run_dir=run_dir,
        input_artifact_ids=_promotion_input_artifact_ids(run_dir, candidate_node_id),
        output_artifact_ids=[
            str(review_artifact_path),
            str(pr_body_path),
            "nat_trace",
        ],
        proposed_command_or_task="discover-promote",
        hidden_seed_ids=hidden_seed_ids,
        workflow_input={
            "candidate_node_id": candidate_node_id,
            "output_dir": str(output_dir),
            "validation_commands": validation_commands or [],
            "risks": risks or [],
        },
    )
    return collect_nat_promotion_result(
        run_dir,
        candidate_node_id=candidate_node_id,
        output_dir=output_dir,
        nat_result=nat_result,
    )


def _write_champion_promotion_artifacts_for_mock(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output: Path | None = None,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
) -> ChampionPromotionResult:
    """Write promotion artifacts from explicit inputs.

    This helper is intended for regression executor mocks. Public discovery
    commands must use :func:`build_champion_promotion_package`, which fails
    closed unless a NAT workflow succeeds first.
    """
    run_dir = Path(run_dir)
    tree_store = ExperimentTreeStore(run_dir)
    candidate_store = CandidateStore(run_dir)
    candidate = candidate_store.get(candidate_node_id)
    if candidate is None:
        raise ValueError(f"unknown candidate node id {candidate_node_id!r}")

    nodes = _candidate_nodes(tree_store, candidate_node_id)
    if not nodes:
        raise ValueError(f"candidate {candidate_node_id!r} has no experiment-tree evidence")
    _assert_promotion_stage_evidence(nodes, candidate_node_id)

    nodes, automated_review, promotion_findings, status = _deterministic_review_state(
        run_dir,
        candidate_node_id,
    )
    output_dir = Path(output) if output is not None else run_dir / candidate_node_id
    record = _load_candidate_record(candidate.candidate_record_path)
    evidence = [_evidence_node(node) for node in nodes]
    all_validation_commands = _validation_commands(nodes, validation_commands)
    all_risks = _risks(
        scenario=_scenario(nodes),
        automated_review=automated_review,
        promotion_findings=promotion_findings,
        user_risks=risks,
    )
    artifact = ChampionPromotionArtifact(
        status=status,
        candidate_node_id=candidate_node_id,
        evaluator_candidate_id=candidate.evaluator_candidate_id,
        run_dir=str(run_dir),
        output_dir=str(output_dir),
        algorithm_summary=_algorithm_summary(candidate, record),
        mdp_effects=_mdp_effects(record),
        seed_policy=_seed_policy(nodes),
        kpi_decomposition=_kpi_decomposition(nodes),
        baseline_comparisons=_baseline_comparisons(nodes),
        runtime_memory=_runtime_memory(nodes),
        evidence=evidence,
        validation_commands=all_validation_commands,
        failure_modes=_failure_modes(nodes, automated_review, promotion_findings),
        risks=all_risks,
        promotion_findings=promotion_findings,
        automated_review=automated_review.model_dump(mode="json"),
        source_artifacts=_source_artifacts(run_dir, candidate, tree_store),
    )
    review_json = json.dumps(artifact.model_dump(mode="json"), indent=2, sort_keys=True)
    pr_body = _render_pr_body(artifact)
    _assert_hidden_promotion_seeds_not_leaked(run_dir, review_json + "\n" + pr_body)

    output_dir.mkdir(parents=True, exist_ok=True)
    review_artifact_path = output_dir / "champion_review.json"
    pr_body_path = output_dir / "champion_pr.md"
    review_artifact_path.write_text(review_json + "\n", encoding="utf-8")
    pr_body_path.write_text(pr_body, encoding="utf-8")
    return ChampionPromotionResult(
        run_dir=run_dir,
        output_dir=output_dir,
        review_artifact_path=review_artifact_path,
        pr_body_path=pr_body_path,
        artifact=artifact,
    )


def collect_nat_promotion_result(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output_dir: Path,
    nat_result: NatWorkflowExecutionResult,
) -> ChampionPromotionResult:
    """Load NAT-produced promotion artifacts into the public result shape."""
    review_artifact_path = output_dir / "champion_review.json"
    pr_body_path = output_dir / "champion_pr.md"
    if not review_artifact_path.exists():
        raise ValueError(f"NAT promotion omitted review artifact: {review_artifact_path}")
    if not pr_body_path.exists():
        raise ValueError(f"NAT promotion omitted PR draft: {pr_body_path}")
    raw = json.loads(review_artifact_path.read_text(encoding="utf-8"))
    artifact = ChampionPromotionArtifact.model_validate(raw)
    if artifact.candidate_node_id != candidate_node_id:
        raise ValueError(
            "NAT promotion artifact candidate does not match requested candidate: "
            f"{artifact.candidate_node_id!r} != {candidate_node_id!r}"
        )
    _assert_nat_package_matches_deterministic_gates(
        run_dir,
        candidate_node_id=candidate_node_id,
        artifact=artifact,
    )
    _assert_hidden_promotion_seeds_not_leaked(
        run_dir,
        review_artifact_path.read_text(encoding="utf-8")
        + "\n"
        + pr_body_path.read_text(encoding="utf-8"),
    )
    return ChampionPromotionResult(
        run_dir=run_dir,
        output_dir=output_dir,
        review_artifact_path=review_artifact_path,
        pr_body_path=pr_body_path,
        artifact=artifact,
        nat_result=nat_result,
    )


def _validate_promotion_inputs(run_dir: Path, candidate_node_id: str) -> None:
    tree_store = ExperimentTreeStore(run_dir)
    candidate_store = CandidateStore(run_dir)
    if candidate_store.get(candidate_node_id) is None:
        raise ValueError(f"unknown candidate node id {candidate_node_id!r}")
    nodes = _candidate_nodes(tree_store, candidate_node_id)
    if not nodes:
        raise ValueError(f"candidate {candidate_node_id!r} has no experiment-tree evidence")
    _deterministic_review_state(run_dir, candidate_node_id)


def _deterministic_review_state(
    run_dir: Path,
    candidate_node_id: str,
) -> tuple[
    list[ExperimentTreeNode],
    AutomatedReviewReport,
    list[PromotionFinding],
    PromotionStatus,
]:
    tree_store = ExperimentTreeStore(run_dir)
    nodes = _candidate_nodes(tree_store, candidate_node_id)
    if not nodes:
        raise ValueError(f"candidate {candidate_node_id!r} has no experiment-tree evidence")
    _assert_promotion_stage_evidence(nodes, candidate_node_id)
    automated_review = review_experiment_tree(
        tree_store,
        promotion_candidate_ids=[candidate_node_id],
    )
    promotion_findings = _promotion_findings(nodes)
    status: PromotionStatus = (
        "blocked"
        if automated_review.status == "rejected"
        or any(finding.severity == "error" for finding in promotion_findings)
        else "needs_human_review"
    )
    return nodes, automated_review, promotion_findings, status


def _assert_nat_package_matches_deterministic_gates(
    run_dir: Path,
    *,
    candidate_node_id: str,
    artifact: ChampionPromotionArtifact,
) -> None:
    _, automated_review, promotion_findings, expected_status = _deterministic_review_state(
        run_dir,
        candidate_node_id,
    )
    if artifact.status != expected_status:
        raise ValueError(
            "NAT promotion artifact status does not match deterministic gates: "
            f"{artifact.status!r} != {expected_status!r}"
        )
    expected_error_categories = {
        finding.category for finding in promotion_findings if finding.severity == "error"
    }
    artifact_error_categories = {
        finding.category for finding in artifact.promotion_findings if finding.severity == "error"
    }
    missing_categories = sorted(expected_error_categories - artifact_error_categories)
    if missing_categories:
        raise ValueError(
            "NAT promotion artifact omitted deterministic blocking finding categories: "
            f"{missing_categories}"
        )
    artifact_review_status = artifact.automated_review.get("status")
    if automated_review.status == "rejected" and artifact_review_status != "rejected":
        raise ValueError(
            "NAT promotion artifact omitted rejected automated review status"
        )


def _promotion_input_artifact_ids(run_dir: Path, candidate_node_id: str) -> list[str]:
    ids = [
        str(run_dir / "candidate_store.json"),
        str(run_dir / "experiment_tree.json"),
        str(run_dir / "run_summary.json"),
    ]
    candidate = CandidateStore(run_dir).get(candidate_node_id)
    if candidate is not None:
        ids.extend(
            str(value)
            for value in (candidate.score_path, candidate.candidate_record_path, candidate.run_dir)
            if value is not None
        )
    analysis_dir = run_dir / "analysis" / candidate_node_id
    if analysis_dir.exists():
        ids.extend(str(path) for path in sorted(analysis_dir.glob("*")))
    return sorted(dict.fromkeys(ids))


def _candidate_nodes(
    tree_store: ExperimentTreeStore,
    candidate_node_id: str,
) -> list[ExperimentTreeNode]:
    return sorted(
        tree_store.nodes_for_candidate(candidate_node_id),
        key=lambda node: (_NODE_TYPE_RANK[node.node_type], node.node_id),
    )


def _load_candidate_record(path: str | None) -> CandidateRecord | None:
    if path is None:
        return None
    record_path = Path(path)
    if not record_path.exists():
        return None
    raw = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    return CandidateRecord(**raw)


def _evidence_node(node: ExperimentTreeNode) -> PromotionEvidenceNode:
    return PromotionEvidenceNode(
        node_id=node.node_id,
        node_type=node.node_type,
        status=node.status,
        gate_name=node.gate_name,
        seed_split=node.seed_split,
        scenario=node.scenario,
        command=node.command,
        metrics=node.metrics,
        baseline_comparisons=node.baseline_comparisons,
        kpi_guardrails=node.kpi_guardrails,
        runtime_sec=node.runtime_sec,
        peak_memory_bytes=node.peak_memory_bytes,
        failure_category=node.failure_category,
        failure_reason=node.failure_reason,
        artifact_paths=node.artifact_paths,
    )


def _promotion_findings(nodes: list[ExperimentTreeNode]) -> list[PromotionFinding]:
    findings: list[PromotionFinding] = []
    promotion_nodes = [
        node
        for node in nodes
        if node.status == "passed"
        and node.seed_split == "promotion"
        and "mean_total_cost" in node.metrics
    ]
    if not promotion_nodes:
        findings.append(
            PromotionFinding(
                severity="error",
                category="missing_held_out_evidence",
                message=(
                    "champion PRs require passed held-out promotion evidence with "
                    "original mean_total_cost"
                ),
            )
        )
        return findings

    if not any(node.baseline_comparisons for node in promotion_nodes):
        findings.append(
            PromotionFinding(
                severity="error",
                category="missing_held_out_baseline_comparison",
                message="held-out promotion evidence must include baseline comparisons",
            )
        )
    else:
        if not any(_has_configured_baseline_comparison(node) for node in promotion_nodes):
            findings.append(
                PromotionFinding(
                    severity="error",
                    category="missing_configured_baseline_comparison",
                    message=(
                        "held-out promotion evidence must include comparison against "
                        "the configured baseline"
                    ),
                )
            )
        if not any(_has_trivial_baseline_comparison(node) for node in promotion_nodes):
            findings.append(
                PromotionFinding(
                    severity="error",
                    category="missing_trivial_policy_comparison",
                    message=(
                        "held-out promotion evidence must include comparison against "
                        "a trivial policy such as no-order"
                    ),
                )
            )
        if not any(
            _has_crn_or_documented_non_crn_baseline(node) for node in promotion_nodes
        ) or any(_has_undocumented_non_crn_baseline(node) for node in promotion_nodes):
            findings.append(
                PromotionFinding(
                    severity="error",
                    category="missing_common_random_numbers",
                    message=(
                        "held-out promotion baseline comparisons must use CRN or "
                        "record an explicit non-CRN reason"
                    ),
                )
            )

    if not any(_improves_configured_baseline(node) for node in promotion_nodes):
        findings.append(
            PromotionFinding(
                severity="error",
                category="missing_held_out_baseline_improvement",
                message=(
                    "held-out promotion evidence must improve mean_total_cost over a "
                    "configured baseline"
                ),
            )
        )

    if not any(node.kpi_guardrails for node in promotion_nodes):
        findings.append(
            PromotionFinding(
                severity="warning",
                category="missing_kpi_guardrail_summary",
                message="held-out promotion evidence should summarize KPI guardrails",
            )
        )
    return findings


def _assert_promotion_stage_evidence(
    nodes: list[ExperimentTreeNode],
    candidate_node_id: str,
) -> None:
    stage_types = {"replication", "aggregation"}
    promotion_stage_nodes = [
        node for node in nodes if node.node_type in stage_types and node.seed_split == "promotion"
    ]
    if promotion_stage_nodes:
        return
    raise ValueError(
        f"candidate {candidate_node_id!r} has no promotion-split replication or "
        "aggregation evidence; run a held_out_promotion or champion_bakeoff gate "
        "before building a champion promotion package"
    )


def _has_configured_baseline_comparison(node: ExperimentTreeNode) -> bool:
    return any(
        not _is_trivial_baseline_comparison(comparison)
        for comparison in node.baseline_comparisons
    )


def _has_trivial_baseline_comparison(node: ExperimentTreeNode) -> bool:
    return any(
        _is_trivial_baseline_comparison(comparison)
        for comparison in node.baseline_comparisons
    )


def _improves_configured_baseline(node: ExperimentTreeNode) -> bool:
    for comparison in node.baseline_comparisons:
        if _is_trivial_baseline_comparison(comparison):
            continue
        if not _baseline_comparison_has_crn_or_reason(comparison):
            continue
        delta = comparison.get("delta_mean_total_cost")
        if isinstance(delta, int | float) and float(delta) < 0.0:
            return True
    return False


def _has_crn_or_documented_non_crn_baseline(node: ExperimentTreeNode) -> bool:
    return any(
        _baseline_comparison_has_crn_or_reason(comparison)
        for comparison in node.baseline_comparisons
    )


def _has_undocumented_non_crn_baseline(node: ExperimentTreeNode) -> bool:
    return any(
        not _baseline_comparison_has_crn_or_reason(comparison)
        for comparison in node.baseline_comparisons
    )


def _is_trivial_baseline_comparison(comparison: dict[str, Any]) -> bool:
    baseline_id = str(comparison.get("baseline_id", "")).lower()
    return any(marker in baseline_id for marker in _TRIVIAL_BASELINE_MARKERS)


def _baseline_comparison_has_crn_or_reason(comparison: dict[str, Any]) -> bool:
    if comparison.get("common_random_numbers") is True:
        return True
    reason = comparison.get("reason")
    return (
        comparison.get("common_random_numbers") is False
        and isinstance(reason, str)
        and bool(reason.strip())
    )


def _algorithm_summary(
    candidate: RunnerNode,
    record: CandidateRecord | None,
) -> dict[str, Any]:
    return {
        "candidate_ref": candidate.candidate_ref,
        "family": candidate.family,
        "representation": candidate.representation,
        "policy_search_representation": candidate.policy_search_representation,
        "hypothesis": candidate.hypothesis,
        "source_kind": candidate.source_kind,
        "mutation_kind": candidate.mutation_kind,
        "parent_ids": candidate.parent_ids,
        "candidate_record_id": record.candidate_id if record is not None else None,
        "record_hypothesis": record.hypothesis if record is not None else None,
    }


def _mdp_effects(record: CandidateRecord | None) -> dict[str, Any]:
    if record is None:
        return {
            "summary": (
                "candidate record unavailable; reviewer must inspect candidate "
                "metadata before promotion"
            ),
            "declared_changes": [],
            "declaration": {},
        }
    declaration = record.mdp_declaration
    declared_changes = _declared_mdp_changes(declaration)
    summary = (
        "candidate metadata declares no MDP changes; simulator semantics remain unchanged"
        if not declared_changes
        else "candidate metadata declares MDP changes requiring explicit modeling review"
    )
    return {
        "summary": summary,
        "declared_changes": declared_changes,
        "declaration": declaration,
    }


def _declared_mdp_changes(declaration: dict[str, Any]) -> list[str]:
    changed: list[str] = []
    for key, value in declaration.items():
        if isinstance(value, dict) and value.get("changes"):
            changed.append(key)
    return sorted(changed)


def _seed_policy(nodes: list[ExperimentTreeNode]) -> dict[str, Any]:
    evidence_splits = sorted({node.seed_split for node in nodes if node.seed_split is not None})
    return {
        "evidence_seed_splits": evidence_splits,
        "search_and_validation_may_be_candidate_visible": True,
        "promotion_seed_ids_hidden": True,
        "promotion_seed_ids_redacted_from_package": True,
        "held_out_promotion_evidence_present": any(
            node.status == "passed" and node.seed_split == "promotion" for node in nodes
        ),
    }


def _kpi_decomposition(nodes: list[ExperimentTreeNode]) -> dict[str, float]:
    for node in _preferred_metric_nodes(nodes):
        if node.metrics:
            return dict(sorted(node.metrics.items()))
    return {}


def _preferred_metric_nodes(nodes: list[ExperimentTreeNode]) -> list[ExperimentTreeNode]:
    passed = [node for node in nodes if node.status == "passed"]
    return [
        *[
            node
            for node in passed
            if node.seed_split == "promotion" and node.node_type == "aggregation"
        ],
        *[node for node in passed if node.seed_split == "promotion"],
        *[node for node in passed if node.node_type == "aggregation"],
        *passed,
    ]


def _baseline_comparisons(nodes: list[ExperimentTreeNode]) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    seen: set[str] = set()
    for node in _preferred_metric_nodes(nodes):
        for comparison in node.baseline_comparisons:
            key = json.dumps(comparison, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            comparisons.append(comparison)
    return comparisons


def _runtime_memory(nodes: list[ExperimentTreeNode]) -> dict[str, Any]:
    runtimes = [node.runtime_sec for node in nodes if node.runtime_sec is not None]
    peak_memory_values = [
        node.peak_memory_bytes for node in nodes if node.peak_memory_bytes is not None
    ]
    return {
        "total_runtime_sec": sum(runtimes) if runtimes else None,
        "max_peak_memory_bytes": max(peak_memory_values) if peak_memory_values else None,
        "by_node": [
            {
                "node_id": node.node_id,
                "node_type": node.node_type,
                "runtime_sec": node.runtime_sec,
                "peak_memory_bytes": node.peak_memory_bytes,
            }
            for node in nodes
        ],
    }


def _validation_commands(
    nodes: list[ExperimentTreeNode],
    user_commands: list[str] | None,
) -> list[str]:
    commands = list(_DEFAULT_VALIDATION_COMMANDS)
    commands.extend(node.command for node in nodes if node.command)
    if user_commands:
        commands.extend(user_commands)
    return list(dict.fromkeys(commands))


def _failure_modes(
    nodes: list[ExperimentTreeNode],
    automated_review: AutomatedReviewReport,
    promotion_findings: list[PromotionFinding],
) -> list[str]:
    messages: list[str] = []
    for node in nodes:
        if node.failure_category or node.failure_reason:
            messages.append(
                f"{node.node_id}: {node.failure_category or 'failure'}"
                f"{': ' + node.failure_reason if node.failure_reason else ''}"
            )
    messages.extend(finding.message for finding in automated_review.findings)
    messages.extend(finding.message for finding in promotion_findings)
    if not messages:
        messages.append("No failure modes were recorded in reviewed evidence artifacts.")
    return list(dict.fromkeys(messages))


def _risks(
    *,
    scenario: str | None,
    automated_review: AutomatedReviewReport,
    promotion_findings: list[PromotionFinding],
    user_risks: list[str] | None,
) -> list[str]:
    risks = ["Human review is required before merge or policy promotion."]
    if scenario == "test_structure_1":
        risks.append(
            "TS1 representation-ranking claims remain limited by documented baseline "
            "calibration and pipeline-observation readiness unless explicitly accepted."
        )
    risks.extend(
        finding.message for finding in automated_review.findings if finding.severity == "warning"
    )
    risks.extend(finding.message for finding in promotion_findings if finding.severity == "warning")
    if user_risks:
        risks.extend(user_risks)
    return list(dict.fromkeys(risks))


def _scenario(nodes: list[ExperimentTreeNode]) -> str | None:
    for node in nodes:
        if node.scenario is not None:
            return node.scenario
    return None


def _source_artifacts(
    run_dir: Path,
    candidate: RunnerNode,
    tree_store: ExperimentTreeStore,
) -> dict[str, str]:
    artifacts = {
        "candidate_store": str(run_dir / "candidate_store.json"),
        "experiment_tree": str(tree_store.path),
    }
    run_summary = run_dir / "run_summary.json"
    if run_summary.exists():
        artifacts["run_summary"] = str(run_summary)
    if candidate.score_path is not None:
        artifacts["score"] = candidate.score_path
    if candidate.candidate_record_path is not None:
        artifacts["candidate_record"] = candidate.candidate_record_path
    if candidate.run_dir is not None:
        artifacts["candidate_eval_dir"] = candidate.run_dir
    return artifacts


def _assert_hidden_promotion_seeds_not_leaked(run_dir: Path, text: str) -> None:
    seed_ids = _promotion_seed_ids(run_dir)
    if not seed_ids:
        raise ValueError("cannot verify hidden promotion seed redaction without promotion seed IDs")
    leaked = find_seed_id_leaks(text, seed_ids)
    if leaked:
        raise ValueError(f"promotion package leaked hidden promotion seed IDs: {leaked}")


def _promotion_seed_ids(run_dir: Path) -> list[int]:
    run_summary = run_dir / "run_summary.json"
    if not run_summary.exists():
        raise ValueError("cannot verify hidden promotion seed redaction without run_summary.json")
    raw = json.loads(run_summary.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("discovery_config"), str):
        raise ValueError("cannot verify hidden promotion seed redaction without discovery_config")
    config_path = Path(raw["discovery_config"])
    if not config_path.exists():
        fallback = run_dir / config_path
        if not fallback.exists():
            raise ValueError(
                "cannot verify hidden promotion seed redaction without discovery config"
            )
        config_path = fallback
    discovery_config = load_discovery_config(config_path)
    promotion_bundle = load_seed_bundle(discovery_config.seeds.promotion)
    return promotion_bundle.seed_ids


def _render_pr_body(artifact: ChampionPromotionArtifact) -> str:
    lines = [
        f"# Champion Promotion: {artifact.candidate_node_id}",
        "",
        "## Status",
        f"- Promotion package status: `{artifact.status}`",
        "- Human review required: yes",
        "- Human decision required before acceptance: yes",
        "- Automation approval allowed: no",
        "- This package is not an approval, merge authorization, or simulator-modeling change.",
        "",
        "## Algorithm Summary",
        f"- Candidate ref: `{artifact.algorithm_summary.get('candidate_ref')}`",
        f"- Family: `{artifact.algorithm_summary.get('family')}`",
        f"- Representation: `{artifact.algorithm_summary.get('representation')}`",
        f"- Hypothesis: {artifact.algorithm_summary.get('hypothesis')}",
        "",
        "## MDP Effects",
        f"- {artifact.mdp_effects['summary']}",
        f"- Declared MDP changes: {artifact.mdp_effects['declared_changes'] or 'none'}",
        "",
        "## Evidence And Seed Policy",
        f"- Evidence seed splits: {artifact.seed_policy['evidence_seed_splits']}",
        "- Promotion seed IDs: hidden and redacted",
        "- Held-out promotion evidence present: "
        f"{artifact.seed_policy['held_out_promotion_evidence_present']}",
        "",
        "## Baselines And KPIs",
    ]
    if artifact.baseline_comparisons:
        for comparison in artifact.baseline_comparisons:
            lines.append(
                "- "
                f"{comparison.get('baseline_id')}: "
                f"delta_mean_total_cost={comparison.get('delta_mean_total_cost')}, "
                f"percent_delta={comparison.get('percent_delta_mean_total_cost')}, "
                f"CRN={comparison.get('common_random_numbers')}"
            )
    else:
        lines.append("- No baseline comparison artifacts found.")
    if artifact.kpi_decomposition:
        for key, value in artifact.kpi_decomposition.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- No KPI metrics found.")

    lines.extend(
        [
            "",
            "## Runtime And Memory",
            f"- Total runtime seconds: {artifact.runtime_memory['total_runtime_sec']}",
            f"- Max peak memory bytes: {artifact.runtime_memory['max_peak_memory_bytes']}",
            "",
            "## Ablations And Replication",
        ]
    )
    for node_type in ("ablation", "replication", "aggregation"):
        matching = [node for node in artifact.evidence if node.node_type == node_type]
        summary = ", ".join(f"{node.node_id}:{node.status}" for node in matching) or "missing"
        lines.append(f"- {node_type}: {summary}")

    lines.extend(["", "## Validation Commands"])
    lines.extend(f"- `{command}`" for command in artifact.validation_commands)

    lines.extend(["", "## Failure Modes And Risks"])
    lines.extend(f"- {message}" for message in artifact.failure_modes)
    lines.extend(f"- Risk: {risk}" for risk in artifact.risks)

    lines.extend(["", "## Source Artifacts"])
    for name, path in artifact.source_artifacts.items():
        lines.append(f"- {name}: `{path}`")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ChampionPromotionArtifact",
    "ChampionPromotionResult",
    "PromotionEvidenceNode",
    "PromotionFinding",
    "PromotionStatus",
    "build_champion_promotion_package",
    "collect_nat_promotion_result",
]
