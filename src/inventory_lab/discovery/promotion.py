"""Champion promotion package generation.

Promotion packages are review artifacts built from evaluator and experiment-tree
outputs. They do not construct simulators, run rollouts, approve candidates, or
change inventory semantics.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from inventory_lab.discovery.agent_runtime import (
    AgentWorkflowExecutionResult,
    AgentWorkflowExecutorProtocol,
    resolve_agent_workflow_config_path,
)
from inventory_lab.discovery.deep_agents_runner import DeepAgentsWorkflowExecutor
from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.experiment_tree import (
    AutomatedReviewReport,
    ExperimentTreeNode,
    ExperimentTreeStore,
    review_experiment_tree,
)
from inventory_lab.discovery.models import (
    AnalysisReport,
    CandidateRecord,
    ChampionPromotionArtifact,
    PromotionEvidenceNode,
    PromotionFinding,
    PromotionSourceArtifactRef,
    PromotionStatus,
)
from inventory_lab.discovery.runner import CandidateStore, RunnerNode
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks
from inventory_lab.discovery.selector import (
    evaluate_promotion_review_candidates,
    promotion_review_preflight_findings,
)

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
_PROMOTION_ARTIFACT_CONTRACT_VERSION = "promotion_artifact_contract.v1"
_GPU_SENSITIVE_IMPLEMENTATION_MECHANISMS = {
    "agent_candidate",
    "trainable_module",
    "trained_checkpoint",
}
_GPU_SENSITIVE_REPRESENTATIONS = {
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
}
_CRITICAL_PREFLIGHT_CATEGORIES = {
    "promotion_input_directory_input",
    "promotion_input_hash_mismatch",
    "promotion_input_malformed_reference",
    "promotion_input_malformed_score_metadata",
    "promotion_input_missing_file",
    "promotion_input_missing_redaction_context",
    "promotion_input_unknown_candidate",
}


class AgentArtifactRef(BaseModel):
    """Explicit artifact reference passed to an agent workflow."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    artifact_kind: str
    path: str | None = None
    artifact_type: Literal["file", "directory"] = "file"
    candidate_visible: bool = True
    hash_basis: Literal["persisted_bytes", "canonical_json"] = "persisted_bytes"
    hash: str | None = None

    @field_validator("artifact_id", "artifact_kind")
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("artifact ref text fields must not be empty")
        return value

    @field_validator("path")
    @classmethod
    def path_text_is_not_empty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("artifact ref path must not be empty")
        return value


class PromotionDraftProse(BaseModel):
    """Agent-authored prose for promotion drafting."""

    model_config = ConfigDict(extra="forbid")

    review_summary: str
    risk_wording: list[str] = Field(default_factory=list)
    pr_body_markdown: str

    @field_validator("review_summary", "pr_body_markdown")
    @classmethod
    def required_text_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("promotion draft prose fields must not be empty")
        return value

    @field_validator("risk_wording")
    @classmethod
    def risk_wording_items_are_not_empty(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip():
                raise ValueError("promotion draft risk wording must not be empty")
        return value


@dataclass(frozen=True)
class ChampionPromotionResult:
    """Returned by :func:`build_champion_promotion_package`."""

    run_dir: Path
    output_dir: Path
    review_artifact_path: Path
    pr_body_path: Path
    artifact: ChampionPromotionArtifact
    agent_result: AgentWorkflowExecutionResult | None = None

    @property
    def nat_result(self) -> AgentWorkflowExecutionResult | None:
        """Compatibility accessor for older tests and callers."""
        return self.agent_result


class PromotionArtifactPreflightError(ValueError):
    """Raised when promotion agent input artifacts fail typed preflight."""

    def __init__(self, findings: list[PromotionFinding]) -> None:
        self.findings = tuple(findings)
        rendered = "; ".join(f"{finding.category}: {finding.message}" for finding in findings)
        super().__init__(f"promotion agent input preflight failed: {rendered}")


class PromotionArtifactStaleError(ValueError):
    """Raised when a champion review artifact predates the current contract."""


def _critical_preflight_findings(
    findings: list[PromotionFinding],
) -> list[PromotionFinding]:
    return [finding for finding in findings if finding.category in _CRITICAL_PREFLIGHT_CATEGORIES]


@dataclass(frozen=True)
class _DeterministicPromotionState:
    nodes: list[ExperimentTreeNode]
    automated_review: AutomatedReviewReport
    promotion_findings: list[PromotionFinding]
    status: PromotionStatus
    artifact: ChampionPromotionArtifact


def build_champion_promotion_package(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output: Path | None = None,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
    agent_workflow_config: Path | None = None,
    agent_executor: AgentWorkflowExecutorProtocol | None = None,
    nat_workflow_config: Path | None = None,
    nat_executor: AgentWorkflowExecutorProtocol | None = None,
) -> ChampionPromotionResult:
    """Run mandatory agent promotion drafting and load output artifacts.

    The agent-produced package is evidence-only. A successful status means the
    package is ready for human review, not approved for merge. The production
    default runs through Deep Agents.
    """
    run_dir = Path(run_dir)
    output_dir = Path(output) if output is not None else run_dir / candidate_node_id
    eligibility_findings = promotion_review_preflight_findings(run_dir, candidate_node_id)
    if _critical_preflight_findings(eligibility_findings):
        raise PromotionArtifactPreflightError(eligibility_findings)
    _validate_promotion_inputs(run_dir, candidate_node_id)
    hidden_seed_ids = _promotion_seed_ids(run_dir)
    deterministic_state = _deterministic_promotion_state(
        run_dir,
        candidate_node_id=candidate_node_id,
        output_dir=output_dir,
        validation_commands=validation_commands,
        risks=risks,
        selector_preflight_findings=eligibility_findings,
    )
    if deterministic_state.status == "blocked":
        draft = _blocked_promotion_draft(candidate_node_id, deterministic_state)
        return _write_final_champion_promotion_artifacts(
            run_dir,
            output_dir=output_dir,
            artifact=deterministic_state.artifact.model_copy(
                update={"drafting_prose": _drafting_prose(draft)}
            ),
            draft=draft,
        )
    state_artifact_path = _write_deterministic_promotion_state(
        run_dir,
        candidate_node_id=candidate_node_id,
        artifact=deterministic_state.artifact,
    )
    input_artifact_refs = _promotion_agent_input_artifact_refs(
        run_dir,
        candidate_node_id,
        deterministic_state_artifact_path=state_artifact_path,
    )
    input_artifact_ids = [artifact.artifact_id for artifact in input_artifact_refs]
    draft_artifact_id = _promotion_draft_artifact_id(candidate_node_id)
    executors_conflict = (
        agent_executor is not None
        and nat_executor is not None
        and agent_executor is not nat_executor
    )
    if executors_conflict:
        raise ValueError("agent_executor and nat_executor must refer to the same executor")
    executor = agent_executor or nat_executor or DeepAgentsWorkflowExecutor()
    workflow_config = resolve_agent_workflow_config_path(
        agent_workflow_config,
        nat_workflow_config,
    ) or Path("configs/discovery/deep_agents/promote.yaml")
    trace_output_artifact_id = "agent_trace"
    agent_result = executor.run(
        workflow_config,
        run_dir=run_dir,
        input_artifact_ids=input_artifact_ids,
        output_artifact_ids=[
            draft_artifact_id,
            trace_output_artifact_id,
        ],
        proposed_command_or_task="discover-promote",
        hidden_seed_ids=hidden_seed_ids,
        workflow_input={
            "candidate_node_id": candidate_node_id,
            "output_dir": str(output_dir),
            "deterministic_promotion_state_artifact_id": _run_relative_artifact_id(
                run_dir,
                state_artifact_path,
            ),
            "promotion_input_artifacts": [
                artifact.model_dump(mode="json") for artifact in input_artifact_refs
            ],
            "promotion_input_artifact_hashes": {
                artifact.artifact_id: artifact.hash for artifact in input_artifact_refs
            },
            "deterministic_status": deterministic_state.status,
            "validation_commands": validation_commands or [],
            "risks": risks or [],
        },
    )
    return collect_agent_promotion_result(
        run_dir,
        candidate_node_id=candidate_node_id,
        output_dir=output_dir,
        agent_result=agent_result,
        validation_commands=validation_commands,
        risks=risks,
    )


def _write_champion_promotion_artifacts_for_mock(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output: Path | None = None,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
) -> ChampionPromotionResult:
    """Write prose-only promotion draft output for regression executor mocks.

    This helper is intended for regression executor mocks. Public discovery
    commands must use :func:`build_champion_promotion_package`, which fails
    closed unless the configured agent workflow succeeds first.
    """
    run_dir = Path(run_dir)
    output_dir = Path(output) if output is not None else run_dir / candidate_node_id
    state = _deterministic_promotion_state(
        run_dir,
        candidate_node_id=candidate_node_id,
        output_dir=output_dir,
        validation_commands=validation_commands,
        risks=risks,
    )
    draft = PromotionDraftProse(
        review_summary=(
            f"Draft promotion notes for {candidate_node_id}; deterministic status is "
            f"{state.status}."
        ),
        risk_wording=["Human review remains required before policy promotion."],
        pr_body_markdown=(
            f"Mock agent draft for {candidate_node_id}. Deterministic status: {state.status}."
        ),
    )
    draft_path = run_dir / _promotion_draft_artifact_id(candidate_node_id)
    draft_path.parent.mkdir(parents=True, exist_ok=True)
    draft_path.write_text(
        json.dumps(draft.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return _write_final_champion_promotion_artifacts(
        run_dir,
        output_dir=output_dir,
        artifact=state.artifact.model_copy(update={"drafting_prose": _drafting_prose(draft)}),
        draft=draft,
    )


def collect_agent_promotion_result(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output_dir: Path,
    agent_result: AgentWorkflowExecutionResult,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
) -> ChampionPromotionResult:
    """Reconstruct final promotion artifacts from deterministic state plus agent prose."""
    draft = _load_agent_promotion_draft(
        run_dir,
        output_artifact_ids=agent_result.output_artifact_ids,
    )
    state = _deterministic_promotion_state(
        run_dir,
        candidate_node_id=candidate_node_id,
        output_dir=output_dir,
        validation_commands=validation_commands,
        risks=risks,
        drafting_prose=_drafting_prose(draft),
        selector_preflight_findings=promotion_review_preflight_findings(run_dir, candidate_node_id),
    )
    result = _write_final_champion_promotion_artifacts(
        run_dir,
        output_dir=output_dir,
        artifact=state.artifact,
        draft=draft,
    )
    return ChampionPromotionResult(
        run_dir=run_dir,
        output_dir=output_dir,
        review_artifact_path=result.review_artifact_path,
        pr_body_path=result.pr_body_path,
        artifact=result.artifact,
        agent_result=agent_result,
    )


def _validate_promotion_inputs(run_dir: Path, candidate_node_id: str) -> None:
    tree_store = ExperimentTreeStore(run_dir)
    candidate_store = CandidateStore(run_dir)
    if candidate_store.get(candidate_node_id) is None:
        raise ValueError(f"unknown candidate node id {candidate_node_id!r}")
    nodes = _candidate_nodes(tree_store, candidate_node_id)
    if not nodes:
        raise ValueError(f"candidate {candidate_node_id!r} has no experiment-tree evidence")


def _deterministic_promotion_state(
    run_dir: Path,
    *,
    candidate_node_id: str,
    output_dir: Path,
    validation_commands: list[str] | None = None,
    risks: list[str] | None = None,
    drafting_prose: dict[str, str] | None = None,
    selector_preflight_findings: list[PromotionFinding] | None = None,
) -> _DeterministicPromotionState:
    tree_store = ExperimentTreeStore(run_dir)
    candidate_store = CandidateStore(run_dir)
    candidate = candidate_store.get(candidate_node_id)
    if candidate is None:
        raise ValueError(f"unknown candidate node id {candidate_node_id!r}")
    nodes, automated_review, promotion_findings, status = _deterministic_review_state(
        run_dir,
        candidate_node_id,
        selector_preflight_findings=selector_preflight_findings,
    )
    record = _load_candidate_record(candidate.candidate_record_path)
    analysis_reports = _load_analysis_reports(run_dir, candidate_node_id)
    evidence = [_evidence_node(node) for node in nodes]
    baseline_comparisons = _baseline_comparisons(nodes)
    kpi_decomposition = _kpi_decomposition(nodes)
    source_artifacts = _source_artifacts(
        run_dir,
        candidate,
        tree_store,
        analysis_reports=analysis_reports,
    )
    source_artifact_refs = _source_artifact_refs(run_dir, candidate_node_id)
    blocker_findings = [finding for finding in promotion_findings if finding.severity == "error"]
    selector_preflight = _selector_preflight_state(
        run_dir,
        candidate_node_id,
        selector_preflight_findings=selector_preflight_findings or [],
    )
    artifact_payload: dict[str, Any] = {
        "schema_version": 1,
        "promotion_contract_version": _PROMOTION_ARTIFACT_CONTRACT_VERSION,
        "producer_state_hash": "0" * 64,
        "producer_state_hash_basis": "canonical_json",
        "status": status,
        "deterministic_status": status,
        "gate_execution_status": _gate_execution_status(nodes),
        "promotion_criteria_status": "blocked" if status == "blocked" else "passed",
        "approval_status": "not_approved" if status == "blocked" else "human_review_pending",
        "human_review_required": True,
        "human_decision_required": True,
        "approval_authority": "explicit_human_decision_only",
        "automation_approval_allowed": False,
        "candidate_node_id": candidate_node_id,
        "evaluator_candidate_id": candidate.evaluator_candidate_id,
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "algorithm_summary": _algorithm_summary(candidate, record),
        "mdp_effects": _mdp_effects(record),
        "seed_policy": _seed_policy(nodes),
        "kpi_decomposition": kpi_decomposition,
        "baseline_comparisons": baseline_comparisons,
        "runtime_memory": _runtime_memory(nodes),
        "evidence": [node.model_dump(mode="json") for node in evidence],
        "validation_commands": _validation_commands(nodes, validation_commands),
        "failure_modes": _failure_modes(
            nodes,
            automated_review,
            promotion_findings,
            analysis_reports=analysis_reports,
        ),
        "risks": _risks(
            scenario=_scenario(nodes),
            automated_review=automated_review,
            promotion_findings=promotion_findings,
            user_risks=risks,
            analysis_reports=analysis_reports,
        ),
        "drafting_prose": dict(drafting_prose or {}),
        "promotion_findings": [finding.model_dump(mode="json") for finding in promotion_findings],
        "blocker_findings": [finding.model_dump(mode="json") for finding in blocker_findings],
        "selector_preflight": selector_preflight,
        "automated_review": automated_review.model_dump(mode="json"),
        "source_artifacts": source_artifacts,
        "source_artifact_refs": [ref.model_dump(mode="json") for ref in source_artifact_refs],
        "source_score_paths": _source_score_paths(source_artifact_refs),
        "kpi_deltas": _kpi_deltas(baseline_comparisons),
    }
    artifact_payload["producer_state_hash"] = _promotion_producer_state_hash(artifact_payload)
    artifact = ChampionPromotionArtifact.model_validate(artifact_payload)
    return _DeterministicPromotionState(
        nodes=nodes,
        automated_review=automated_review,
        promotion_findings=promotion_findings,
        status=status,
        artifact=artifact,
    )


def _write_deterministic_promotion_state(
    run_dir: Path,
    *,
    candidate_node_id: str,
    artifact: ChampionPromotionArtifact,
) -> Path:
    state_path = run_dir / candidate_node_id / "promotion_deterministic_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_json = json.dumps(artifact.model_dump(mode="json"), indent=2, sort_keys=True)
    _assert_hidden_promotion_seeds_not_leaked(run_dir, state_json)
    state_path.write_text(state_json + "\n", encoding="utf-8")
    return state_path


def _write_final_champion_promotion_artifacts(
    run_dir: Path,
    *,
    output_dir: Path,
    artifact: ChampionPromotionArtifact,
    draft: PromotionDraftProse,
) -> ChampionPromotionResult:
    review_json = json.dumps(artifact.model_dump(mode="json"), indent=2, sort_keys=True)
    pr_body = _render_pr_body(artifact, draft=draft)
    ChampionPromotionArtifact.model_validate(json.loads(review_json))
    _assert_hidden_promotion_seeds_not_leaked(run_dir, review_json + "\n" + pr_body)

    output_dir.mkdir(parents=True, exist_ok=True)
    review_artifact_path = output_dir / "champion_review.json"
    pr_body_path = output_dir / "champion_pr.md"
    if review_artifact_path.exists():
        try:
            load_champion_promotion_artifact(review_artifact_path)
        except PromotionArtifactStaleError:
            _quarantine_stale_champion_review(review_artifact_path)
    review_artifact_path.write_text(review_json + "\n", encoding="utf-8")
    pr_body_path.write_text(pr_body, encoding="utf-8")
    final_artifact = load_champion_promotion_artifact(review_artifact_path)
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
        artifact=final_artifact,
    )


def _promotion_draft_artifact_id(candidate_node_id: str) -> str:
    return str(Path(candidate_node_id) / "promotion_draft.json")


def _load_agent_promotion_draft(
    run_dir: Path,
    *,
    output_artifact_ids: list[str],
) -> PromotionDraftProse:
    for artifact_id in output_artifact_ids:
        if Path(artifact_id).name != "promotion_draft.json":
            continue
        draft_path = Path(artifact_id)
        if not draft_path.is_absolute():
            draft_path = run_dir / draft_path
        raw = json.loads(draft_path.read_text(encoding="utf-8"))
        return PromotionDraftProse.model_validate(raw)
    raise ValueError("agent promotion result omitted prose-only promotion_draft.json")


def _drafting_prose(draft: PromotionDraftProse) -> dict[str, str]:
    prose = {
        "review_summary": draft.review_summary,
    }
    if draft.risk_wording:
        prose["risk_wording"] = "\n".join(draft.risk_wording)
    return prose


def _deterministic_review_state(
    run_dir: Path,
    candidate_node_id: str,
    *,
    selector_preflight_findings: list[PromotionFinding] | None = None,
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
    automated_review = review_experiment_tree(
        tree_store,
        promotion_candidate_ids=[candidate_node_id],
    )
    promotion_findings = _promotion_stage_evidence_findings(nodes, candidate_node_id)
    promotion_findings.extend(_promotion_findings(nodes))
    promotion_findings.extend(_promotion_score_metadata_findings(run_dir, candidate_node_id))
    promotion_findings.extend(selector_preflight_findings or [])
    promotion_findings.extend(_automated_review_promotion_findings(automated_review))
    promotion_findings = _dedupe_promotion_findings(promotion_findings)
    status: PromotionStatus = (
        "blocked"
        if automated_review.status == "rejected"
        or any(finding.severity == "error" for finding in promotion_findings)
        else "needs_human_review"
    )
    return nodes, automated_review, promotion_findings, status


def _promotion_input_artifact_ids(run_dir: Path, candidate_node_id: str) -> list[str]:
    return [
        artifact.artifact_id
        for artifact in _promotion_agent_input_artifact_refs(run_dir, candidate_node_id)
    ]


def _promotion_agent_input_artifact_refs(
    run_dir: Path,
    candidate_node_id: str,
    *,
    deterministic_state_artifact_path: Path | None = None,
) -> list[AgentArtifactRef]:
    specs: list[tuple[str, Path | str | None, str]] = []
    if deterministic_state_artifact_path is not None:
        specs.append(
            (
                "promotion_state",
                deterministic_state_artifact_path,
                "deterministic promotion state",
            )
        )
    specs.extend(_promotion_input_artifact_specs(run_dir, candidate_node_id))
    refs, findings = _build_typed_promotion_artifact_refs(run_dir, specs)
    findings.extend(_promotion_artifact_ref_findings(run_dir, refs))
    findings.extend(_promotion_score_metadata_findings(run_dir, candidate_node_id))
    if findings:
        raise PromotionArtifactPreflightError(findings)
    return refs


def _promotion_input_artifact_specs(
    run_dir: Path,
    candidate_node_id: str,
) -> list[tuple[str, Path | str | None, str]]:
    specs: list[tuple[str, Path | str | None, str]] = [
        ("gate_summary", run_dir / "candidate_store.json", "candidate store"),
        ("gate_summary", run_dir / "experiment_tree.json", "experiment tree"),
        ("gate_summary", run_dir / "run_summary.json", "run summary"),
    ]
    candidate = CandidateStore(run_dir).get(candidate_node_id)
    if candidate is None:
        specs.append(("gate_summary", None, "candidate store entry"))
        return specs
    specs.extend(
        [
            ("gate_summary", candidate.score_path, "candidate score"),
            ("gate_summary", candidate.candidate_record_path, "candidate record"),
        ]
    )
    record = _load_candidate_record(candidate.candidate_record_path)
    if record is not None and record.implementation_provenance is not None:
        specs.extend(
            _candidate_harness_promotion_artifact_specs(record)
        )
    analysis_dir = run_dir / "analysis" / candidate_node_id
    if analysis_dir.exists():
        specs.extend(
            ("analysis_report", path, f"analysis artifact {path.name}")
            for path in sorted(analysis_dir.glob("*"))
        )
    return specs


def _candidate_harness_promotion_artifact_specs(
    record: CandidateRecord,
) -> list[tuple[str, Path | str | None, str]]:
    provenance = record.implementation_provenance
    if provenance is None:
        return []
    return [
        (
            "candidate_harness",
            provenance.candidate_harness_manifest_path,
            "candidate harness manifest",
        ),
        (
            "candidate_harness",
            provenance.candidate_harness_run_record_path,
            "candidate harness run record",
        ),
        (
            "candidate_harness",
            provenance.candidate_workspace_output_summary_path,
            "candidate workspace output summary",
        ),
        (
            "candidate_harness",
            provenance.review_record_path,
            "candidate harness review record",
        ),
    ]


def _build_typed_promotion_artifact_refs(
    run_dir: Path,
    specs: list[tuple[str, Path | str | None, str]],
) -> tuple[list[AgentArtifactRef], list[PromotionFinding]]:
    refs: list[AgentArtifactRef] = []
    findings: list[PromotionFinding] = []
    seen: set[str] = set()
    for artifact_kind, raw_path, label in specs:
        ref, finding = _typed_promotion_artifact_ref(
            run_dir,
            raw_path,
            artifact_kind=artifact_kind,
            label=label,
        )
        if finding is not None:
            findings.append(finding)
            continue
        if ref is None:
            continue
        if ref.artifact_id in seen:
            continue
        seen.add(ref.artifact_id)
        refs.append(ref)
    return refs, findings


def _typed_promotion_artifact_ref(
    run_dir: Path,
    raw_path: Path | str | None,
    *,
    artifact_kind: str,
    label: str,
) -> tuple[AgentArtifactRef | None, PromotionFinding | None]:
    if raw_path is None or not str(raw_path).strip():
        return None, _promotion_artifact_preflight_finding(
            "malformed_reference",
            f"promotion agent input {label} has no artifact path",
        )
    raw = Path(str(raw_path))
    if ".." in raw.parts:
        return None, _promotion_artifact_preflight_finding(
            "malformed_reference",
            f"promotion agent input {label} contains path traversal: {raw_path}",
        )
    path = _resolve_promotion_artifact_path(run_dir, raw)
    try:
        relative_path = path.resolve().relative_to(run_dir.resolve()).as_posix()
    except ValueError:
        return None, _promotion_artifact_preflight_finding(
            "malformed_reference",
            f"promotion agent input {label} is outside run_dir: {raw_path}",
        )
    if not path.exists():
        return None, _promotion_artifact_preflight_finding(
            "missing_file",
            f"promotion agent input {label} is missing: {relative_path}",
        )
    if path.is_dir():
        return None, _promotion_artifact_preflight_finding(
            "directory_input",
            f"promotion agent input {label} is a directory: {relative_path}",
        )
    if not path.is_file():
        return None, _promotion_artifact_preflight_finding(
            "malformed_reference",
            f"promotion agent input {label} is not a regular file: {relative_path}",
        )
    return (
        AgentArtifactRef(
            artifact_id=relative_path,
            artifact_kind=artifact_kind,
            path=relative_path,
            artifact_type="file",
            candidate_visible=False,
            hash_basis="persisted_bytes",
            hash=_file_sha256(path),
        ),
        None,
    )


def _resolve_promotion_artifact_path(run_dir: Path, raw_path: Path) -> Path:
    if raw_path.is_absolute():
        return raw_path
    candidates = [run_dir / raw_path, raw_path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _promotion_artifact_ref_findings(
    run_dir: Path,
    refs: list[AgentArtifactRef],
) -> list[PromotionFinding]:
    findings: list[PromotionFinding] = []
    for ref in refs:
        if ref.artifact_type != "file":
            findings.append(
                _promotion_artifact_preflight_finding(
                    "directory_input",
                    f"promotion agent input {ref.artifact_id} is not declared as a file",
                )
            )
            continue
        raw_path = ref.path or ref.artifact_id
        try:
            path = (run_dir / raw_path).resolve()
            relative_path = path.relative_to(run_dir.resolve()).as_posix()
        except ValueError:
            findings.append(
                _promotion_artifact_preflight_finding(
                    "malformed_reference",
                    f"promotion agent input {ref.artifact_id} is outside run_dir",
                )
            )
            continue
        if not path.exists():
            findings.append(
                _promotion_artifact_preflight_finding(
                    "missing_file",
                    f"promotion agent input {ref.artifact_id} is missing: {relative_path}",
                )
            )
            continue
        if path.is_dir():
            findings.append(
                _promotion_artifact_preflight_finding(
                    "directory_input",
                    f"promotion agent input {ref.artifact_id} is a directory: {relative_path}",
                )
            )
            continue
        actual_hash = _file_sha256(path)
        if ref.hash is not None and ref.hash != actual_hash:
            findings.append(
                _promotion_artifact_preflight_finding(
                    "hash_mismatch",
                    (
                        f"promotion agent input {ref.artifact_id} hash mismatch: "
                        f"expected {ref.hash}, got {actual_hash}"
                    ),
                )
            )
    return findings


def _promotion_score_metadata_findings(
    run_dir: Path,
    candidate_node_id: str,
) -> list[PromotionFinding]:
    candidate = CandidateStore(run_dir).get(candidate_node_id)
    if candidate is None or candidate.score_path is None:
        return []
    score_path = _resolve_promotion_artifact_path(run_dir, Path(candidate.score_path))
    if not score_path.exists() or not score_path.is_file():
        return []
    try:
        raw = json.loads(score_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [
            _promotion_artifact_preflight_finding(
                "malformed_score_metadata",
                f"promotion score metadata is not valid JSON: {exc}",
            )
        ]
    if not isinstance(raw, dict):
        return [
            _promotion_artifact_preflight_finding(
                "malformed_score_metadata",
                "promotion score metadata must be a JSON object",
            )
        ]

    seed_split = raw.get("seed_split")
    status = raw.get("status")
    metrics = raw.get("metrics")
    findings: list[PromotionFinding] = []
    if seed_split != "promotion":
        findings.append(
            _promotion_artifact_preflight_finding(
                "non_promotion_score_metadata",
                (
                    "promotion package requires stored score metadata "
                    f"seed_split='promotion', got {seed_split!r}"
                ),
            )
        )
    if status != "passed":
        findings.append(
            _promotion_artifact_preflight_finding(
                "non_passing_score_metadata",
                f"promotion package requires stored score status='passed', got {status!r}",
            )
        )
    if not isinstance(metrics, dict) or "mean_total_cost" not in metrics:
        findings.append(
            _promotion_artifact_preflight_finding(
                "missing_score_metric",
                "promotion score metadata must include original mean_total_cost",
            )
        )
    record = _load_candidate_record(candidate.candidate_record_path)
    findings.extend(_promotion_gpu_runtime_probe_findings(raw, record))
    findings.extend(_promotion_ts1_readiness_findings(run_dir, raw, record))
    return findings


def _promotion_gpu_runtime_probe_findings(
    score_raw: dict[str, Any],
    record: CandidateRecord | None,
) -> list[PromotionFinding]:
    if not _promotion_requires_gpu_runtime_probe(score_raw, record):
        return []
    if _score_has_gpu_runtime_probe(score_raw):
        return []
    return [
        _promotion_artifact_preflight_finding(
            "missing_gpu_runtime_probe",
            (
                "GPU-sensitive promotion claims require a passed runtime_gpu_hot_path "
                "gate with CUDA-visible synchronization evidence"
            ),
        )
    ]


def _promotion_requires_gpu_runtime_probe(
    score_raw: dict[str, Any],
    record: CandidateRecord | None,
) -> bool:
    if score_raw.get("seed_split") != "promotion":
        return False
    if record is None:
        return False
    if record.implementation_mechanism in _GPU_SENSITIVE_IMPLEMENTATION_MECHANISMS:
        return True
    return record.policy_search_representation in _GPU_SENSITIVE_REPRESENTATIONS


def _score_has_gpu_runtime_probe(score_raw: dict[str, Any]) -> bool:
    gates = score_raw.get("gates")
    if not isinstance(gates, list):
        return False
    for gate in gates:
        if not isinstance(gate, dict):
            continue
        details = gate.get("details")
        if not isinstance(details, dict):
            continue
        if details.get("kind") != "runtime_gpu_hot_path":
            continue
        if gate.get("status") != "passed":
            continue
        if (
            details.get("runtime_category") == "cuda_runtime_sync_probe"
            and details.get("cuda_visible") is True
            and details.get("gpu_synchronization_evidence") is True
        ):
            return True
    return False


def _promotion_ts1_readiness_findings(
    run_dir: Path,
    score_raw: dict[str, Any],
    record: CandidateRecord | None,
) -> list[PromotionFinding]:
    if score_raw.get("scenario") != "test_structure_1":
        return []
    if record is None or record.policy_search_representation not in _GPU_SENSITIVE_REPRESENTATIONS:
        return []
    artifacts = score_raw.get("artifacts")
    if not isinstance(artifacts, dict):
        return [
            _promotion_artifact_preflight_finding(
                "missing_ts1_readiness",
                "TS1 promotion claims require a ts1_readiness artifact",
            )
        ]
    readiness_ref = artifacts.get("ts1_readiness")
    if not isinstance(readiness_ref, str) or not readiness_ref.strip():
        return [
            _promotion_artifact_preflight_finding(
                "missing_ts1_readiness",
                "TS1 promotion claims require a ts1_readiness artifact",
            )
        ]
    readiness_path = _resolve_promotion_artifact_path(run_dir, Path(readiness_ref))
    try:
        readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return [
            _promotion_artifact_preflight_finding(
                "missing_ts1_readiness",
                f"TS1 readiness artifact is unreadable: {type(exc).__name__}: {exc}",
            )
        ]
    except json.JSONDecodeError as exc:
        return [
            _promotion_artifact_preflight_finding(
                "malformed_ts1_readiness",
                f"TS1 readiness artifact is not valid JSON: {exc}",
            )
        ]
    if not isinstance(readiness, dict) or readiness.get("required") is not True:
        return [
            _promotion_artifact_preflight_finding(
                "malformed_ts1_readiness",
                "TS1 readiness artifact must be a JSON object with required=true",
            )
        ]
    if readiness.get("representation_ranking_claim_allowed") is True:
        return []
    limitation = readiness.get("limitation_label")
    if isinstance(limitation, str) and limitation.strip():
        return [
            _promotion_artifact_preflight_finding(
                "ts1_interface_only_claim",
                (
                    "TS1 readiness currently permits interface-only evidence, not "
                    f"representation-ranking promotion claims: {limitation}"
                ),
            )
        ]
    return [
        _promotion_artifact_preflight_finding(
            "missing_ts1_readiness_limitation",
            (
                "TS1 readiness must either allow representation ranking or carry an "
                "explicit interface-only limitation label"
            ),
        )
    ]


def _promotion_artifact_preflight_finding(category: str, message: str) -> PromotionFinding:
    return PromotionFinding(
        severity="error",
        category=f"promotion_input_{category}",
        message=message,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_relative_artifact_id(run_dir: Path, artifact_path: Path) -> str:
    try:
        return str(artifact_path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return str(artifact_path)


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


def _load_analysis_reports(run_dir: Path, candidate_node_id: str) -> list[AnalysisReport]:
    report_paths = sorted((run_dir / "analysis").glob("*/analysis_report.json"))
    reports: list[AnalysisReport] = []
    for report_path in report_paths:
        try:
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            report = AnalysisReport.model_validate(raw)
        except Exception:
            continue
        if report.candidate_id == candidate_node_id:
            reports.append(report)
    return reports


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
    findings = _promotion_stage_evidence_findings(nodes, candidate_node_id)
    if not findings:
        return
    raise ValueError(findings[0].message)


def _promotion_stage_evidence_findings(
    nodes: list[ExperimentTreeNode],
    candidate_node_id: str,
) -> list[PromotionFinding]:
    stage_types = {"replication", "aggregation"}
    promotion_stage_nodes = [
        node for node in nodes if node.node_type in stage_types and node.seed_split == "promotion"
    ]
    if promotion_stage_nodes:
        return []
    return [
        PromotionFinding(
            severity="error",
            category="missing_promotion_stage_evidence",
            message=(
                f"candidate {candidate_node_id!r} has no promotion-split replication or "
                "aggregation evidence; run a held_out_promotion or champion_bakeoff gate "
                "before building a champion promotion package"
            ),
        )
    ]


def _dedupe_promotion_findings(
    findings: list[PromotionFinding],
) -> list[PromotionFinding]:
    by_key = {
        (finding.severity, finding.category, finding.message): finding for finding in findings
    }
    return [by_key[key] for key in sorted(by_key)]


def _automated_review_promotion_findings(
    automated_review: AutomatedReviewReport,
) -> list[PromotionFinding]:
    return [
        PromotionFinding(
            severity=finding.severity,
            category=f"automated_review_{finding.category}",
            message=finding.message,
        )
        for finding in automated_review.findings
    ]


def _has_configured_baseline_comparison(node: ExperimentTreeNode) -> bool:
    return any(
        not _is_trivial_baseline_comparison(comparison) for comparison in node.baseline_comparisons
    )


def _has_trivial_baseline_comparison(node: ExperimentTreeNode) -> bool:
    return any(
        _is_trivial_baseline_comparison(comparison) for comparison in node.baseline_comparisons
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
    *,
    analysis_reports: list[AnalysisReport] | None = None,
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
    for report in analysis_reports or []:
        messages.extend(report.failure_modes)
        if not report.credible_scientific_improvement:
            messages.append(
                "Analysis report does not mark this candidate as a credible scientific improvement."
            )
    if not messages:
        messages.append("No failure modes were recorded in reviewed evidence artifacts.")
    return list(dict.fromkeys(messages))


def _risks(
    *,
    scenario: str | None,
    automated_review: AutomatedReviewReport,
    promotion_findings: list[PromotionFinding],
    user_risks: list[str] | None,
    analysis_reports: list[AnalysisReport] | None = None,
) -> list[str]:
    risks = ["Human review is required before merge or policy promotion."]
    risks.extend(
        finding.message for finding in automated_review.findings if finding.severity == "warning"
    )
    risks.extend(finding.message for finding in promotion_findings if finding.severity == "warning")
    for report in analysis_reports or []:
        if report.guardrail_status:
            risks.append(f"Analysis guardrail status: {report.guardrail_status}")
        if not report.credible_scientific_improvement:
            risks.append("Analysis did not mark the evidence as a credible scientific improvement.")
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
    *,
    analysis_reports: list[AnalysisReport] | None = None,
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
    for idx, report in enumerate(analysis_reports or []):
        suffix = "" if idx == 0 else f"_{idx + 1}"
        report_path = run_dir / "analysis" / report.candidate_id / "analysis_report.json"
        markdown_path = run_dir / "analysis" / report.candidate_id / "report.md"
        if report_path.exists():
            artifacts[f"analysis_report{suffix}"] = str(report_path)
        if markdown_path.exists():
            artifacts[f"analysis_markdown{suffix}"] = str(markdown_path)
    return artifacts


def _source_artifact_refs(
    run_dir: Path,
    candidate_node_id: str,
) -> list[PromotionSourceArtifactRef]:
    refs, _findings = _build_typed_promotion_artifact_refs(
        run_dir,
        _promotion_input_artifact_specs(run_dir, candidate_node_id),
    )
    source_refs: list[PromotionSourceArtifactRef] = []
    for ref in refs:
        if ref.hash is None:
            continue
        source_refs.append(
            PromotionSourceArtifactRef(
                kind=ref.artifact_kind,
                path=ref.path or ref.artifact_id,
                hash=ref.hash,
                hash_basis=ref.hash_basis,
                candidate_visible=False,
            )
        )
    return source_refs


def _source_score_paths(refs: list[PromotionSourceArtifactRef]) -> list[str]:
    paths = [
        ref.path
        for ref in refs
        if ref.kind in {"candidate_score_summary", "score", "gate_summary"}
        and Path(ref.path).name == "score.json"
    ]
    return sorted(dict.fromkeys(paths))


def _kpi_deltas(baseline_comparisons: list[dict[str, Any]]) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for comparison in baseline_comparisons:
        baseline_id = str(comparison.get("baseline_id", "")).strip()
        if not baseline_id:
            continue
        for key in ("delta_mean_total_cost", "percent_delta_mean_total_cost"):
            value = comparison.get(key)
            if isinstance(value, int | float):
                deltas[f"{baseline_id}.{key}"] = float(value)
    return dict(sorted(deltas.items()))


def _gate_execution_status(nodes: list[ExperimentTreeNode]) -> str:
    if any(node.status == "failed" for node in nodes):
        return "failed"
    if any(node.status == "passed" and node.seed_split == "promotion" for node in nodes):
        return "passed"
    if any(node.status == "passed" for node in nodes):
        return "passed_without_promotion_split"
    return "blocked"


def _selector_preflight_state(
    run_dir: Path,
    candidate_node_id: str,
    *,
    selector_preflight_findings: list[PromotionFinding],
) -> dict[str, Any]:
    try:
        candidates = evaluate_promotion_review_candidates(run_dir)
    except Exception as exc:
        return {
            "eligibility": "promotion-reviewed",
            "candidate_node_id": candidate_node_id,
            "eligible": False,
            "error": str(exc),
            "findings": [
                finding.model_dump(mode="json") for finding in selector_preflight_findings
            ],
        }
    candidate = next(
        (item for item in candidates if item.candidate_node_id == candidate_node_id),
        None,
    )
    if candidate is None:
        return {
            "eligibility": "promotion-reviewed",
            "candidate_node_id": candidate_node_id,
            "eligible": False,
            "findings": [
                finding.model_dump(mode="json") for finding in selector_preflight_findings
            ],
        }
    return {
        "eligibility": "promotion-reviewed",
        "candidate_node_id": candidate.candidate_node_id,
        "eligible": candidate.eligible,
        "promotion_criteria_status": "passed" if candidate.eligible else "blocked",
        "primary_metric": candidate.primary_metric,
        "rejection_reasons": [
            reason.model_dump(mode="json") for reason in candidate.rejection_reasons
        ],
        "artifact_refs": [ref.model_dump(mode="json") for ref in candidate.artifact_refs],
        "findings": [finding.model_dump(mode="json") for finding in selector_preflight_findings],
    }


def _promotion_producer_state_hash(payload: dict[str, Any]) -> str:
    hash_payload = {
        "schema_version": payload["schema_version"],
        "promotion_contract_version": payload["promotion_contract_version"],
        "candidate_node_id": payload["candidate_node_id"],
        "evaluator_candidate_id": payload["evaluator_candidate_id"],
        "deterministic_status": payload["deterministic_status"],
        "gate_execution_status": payload["gate_execution_status"],
        "promotion_criteria_status": payload["promotion_criteria_status"],
        "approval_status": payload["approval_status"],
        "candidate_record": _source_ref_payload(payload, "candidate_record"),
        "promotion_score": _source_ref_payload(payload, "score.json"),
        "selector_preflight": payload["selector_preflight"],
        "promotion_findings": payload["promotion_findings"],
        "blocker_findings": payload["blocker_findings"],
        "automated_review": payload["automated_review"],
        "baseline_comparisons": payload["baseline_comparisons"],
        "kpi_decomposition": payload["kpi_decomposition"],
        "seed_policy": payload["seed_policy"],
        "source_artifact_refs": payload["source_artifact_refs"],
        "source_score_paths": payload["source_score_paths"],
        "kpi_deltas": payload["kpi_deltas"],
    }
    return hashlib.sha256(
        json.dumps(hash_payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _source_ref_payload(payload: dict[str, Any], marker: str) -> list[dict[str, Any]]:
    refs = payload.get("source_artifact_refs", [])
    return [
        ref
        for ref in refs
        if isinstance(ref, dict)
        and (
            ref.get("kind") == marker
            or Path(str(ref.get("path", ""))).name == marker
            or marker in str(ref.get("path", ""))
        )
    ]


def _blocked_promotion_draft(
    candidate_node_id: str,
    state: _DeterministicPromotionState,
) -> PromotionDraftProse:
    blockers = [
        finding.message
        for finding in state.artifact.blocker_findings
        if finding.severity == "error"
    ]
    return PromotionDraftProse(
        review_summary=(
            f"Promotion package for {candidate_node_id} is blocked by deterministic "
            "promotion criteria."
        ),
        risk_wording=blockers
        or ["Promotion criteria did not pass; human acceptance is not available."],
        pr_body_markdown=(
            f"Blocked promotion draft for {candidate_node_id}. Deterministic blockers "
            "must be resolved before human review eligibility."
        ),
    )


def load_champion_promotion_artifact(
    path: Path,
    *,
    quarantine_stale: bool = False,
) -> ChampionPromotionArtifact:
    """Load a current-contract champion review artifact or mark it stale."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        artifact = ChampionPromotionArtifact.model_validate(raw)
        actual_hash = _promotion_producer_state_hash(artifact.model_dump(mode="json"))
        if actual_hash != artifact.producer_state_hash:
            raise PromotionArtifactStaleError(
                "champion_review.json producer_state_hash does not match current state"
            )
        return artifact
    except Exception as exc:
        if quarantine_stale and path.exists():
            _quarantine_stale_champion_review(path)
        if isinstance(exc, PromotionArtifactStaleError):
            raise
        raise PromotionArtifactStaleError(
            f"champion_review.json lacks current promotion contract anchors: {exc}"
        ) from exc


def _quarantine_stale_champion_review(path: Path) -> Path:
    target = path.with_name(path.name + ".stale")
    if target.exists():
        suffix = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        target = path.with_name(path.name + f".stale.{suffix}")
    path.replace(target)
    return target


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


def _render_pr_body(
    artifact: ChampionPromotionArtifact,
    *,
    draft: PromotionDraftProse | None = None,
) -> str:
    lines = [
        f"# Champion Promotion: {artifact.candidate_node_id}",
        "",
        "## Status",
        f"- Promotion package status: `{artifact.status}`",
        f"- Deterministic status: `{artifact.deterministic_status}`",
        f"- Gate execution status: `{artifact.gate_execution_status}`",
        f"- Promotion criteria status: `{artifact.promotion_criteria_status}`",
        f"- Approval status: `{artifact.approval_status}`",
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

    if draft is not None:
        lines.extend(
            [
                "",
                "## Drafted Review Prose",
                draft.review_summary,
            ]
        )
        if draft.risk_wording:
            lines.extend(["", "### Drafted Risk Wording"])
            lines.extend(f"- {risk}" for risk in draft.risk_wording)
        lines.extend(["", "### Drafted PR Notes", draft.pr_body_markdown])

    lines.extend(["", "## Source Artifacts"])
    for ref in artifact.source_artifact_refs:
        lines.append(f"- {ref.kind}: `{ref.path}` sha256={ref.hash}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ChampionPromotionArtifact",
    "ChampionPromotionResult",
    "PromotionArtifactPreflightError",
    "PromotionArtifactStaleError",
    "PromotionEvidenceNode",
    "PromotionFinding",
    "PromotionStatus",
    "build_champion_promotion_package",
    "collect_agent_promotion_result",
    "load_champion_promotion_artifact",
]
