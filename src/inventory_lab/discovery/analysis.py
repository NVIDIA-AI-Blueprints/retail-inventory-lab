"""Candidate analysis and solution-memory generation.

Analysis reads immutable discovery artifacts and writes reports plus solution
database records. It does not construct simulators, run rollouts, alter
candidate code, or approve promotion.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import yaml
from pydantic import ValidationError

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig
from inventory_lab.discovery.analysis_evidence import (
    AnalysisEvidenceMemory,
    AnalysisEvidencePackBuildResult,
)
from inventory_lab.discovery.artifacts import DiscoveryArtifactStore, read_json_artifact
from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.experiment_tree import ExperimentTreeNode, ExperimentTreeStore
from inventory_lab.discovery.models import (
    AnalysisReport,
    CandidateRecord,
    CandidateStatus,
    DiscoveryScore,
    EvaluationGateResult,
    FailureCategory,
    ReviewRecord,
    SolutionDatabaseRecord,
)
from inventory_lab.discovery.nat_runner import (
    NatWorkflowExecutionResult,
    NatWorkflowExecutor,
    NatWorkflowExecutorProtocol,
)
from inventory_lab.discovery.runner import CandidateStore, RunnerNode
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks
from inventory_lab.discovery.solution_db import (
    SolutionDatabaseWriteResult,
    append_solution_database_records,
    load_solution_database,
    stable_record_hash,
)

_HIDDEN_SEED_TOKEN = "[hidden_promotion_seed]"
_HIDDEN_PATH_TOKEN = "[REDACTED_HIDDEN_PATH]"
_HIDDEN_PATH_MARKERS = ("hidden_promotion", "hidden_stress")
_SAFE_PATH_RE = re.compile(r"[^0-9A-Za-z._-]+")
_STATIC_FAILURE_CATEGORIES = {
    "static_check_failed",
    "import_failed",
    "invalid_interface",
    "shape_or_device_mismatch",
    "forbidden_side_effect",
    "hidden_seed_access",
    "future_randomness_leakage",
    "semantic_drift",
    "hidden_cpu_sync",
}
_INTERESTING_FAILURE_CATEGORIES = {
    "timeout",
    "memory_budget_exceeded",
    "unreproducible_artifact",
    "simulator_invariant_failed",
    "nan_or_inf",
}
_FAILURE_CATEGORIES = set(get_args(FailureCategory))
_CANDIDATE_STATUSES = set(get_args(CandidateStatus))
_TRIVIAL_BASELINE_MARKERS = ("trivial", "no_order", "no-order")
_TS1_REPRESENTATION_CLAIM_REPRESENTATIONS = {
    "centralized_mlp",
    "decentralized_mlp",
    "gnn_policy",
}


@dataclass(frozen=True)
class DiscoveryAnalysisCandidateResult:
    """Analysis artifacts for one candidate attempt."""

    candidate_id: str
    report: AnalysisReport
    analysis_report_path: Path
    markdown_report_path: Path
    solution_record: SolutionDatabaseRecord


@dataclass(frozen=True)
class DiscoveryAnalysisResult:
    """Returned by :func:`run_discover_analyze`."""

    run_dir: Path
    candidate_results: list[DiscoveryAnalysisCandidateResult]
    summary_path: Path
    solution_database: SolutionDatabaseWriteResult
    analysis_evidence_pack_path: Path | None = None
    analysis_evidence_pack_artifact_id: str | None = None
    analysis_evidence_pack_id: str | None = None
    analysis_evidence_pack_hash: str | None = None
    analysis_evidence_budget_report: dict[str, Any] | None = None
    nat_result: NatWorkflowExecutionResult | None = None

    @property
    def analysis_report_paths(self) -> list[Path]:
        return [result.analysis_report_path for result in self.candidate_results]

    @property
    def markdown_report_paths(self) -> list[Path]:
        return [result.markdown_report_path for result in self.candidate_results]


@dataclass(frozen=True)
class _LoadedCandidateArtifacts:
    node: RunnerNode
    score: DiscoveryScore | None
    score_raw: dict[str, Any] | None
    candidate_record: CandidateRecord | None
    review_record: ReviewRecord | None
    gate_results: list[EvaluationGateResult]
    experiment_nodes: list[ExperimentTreeNode]
    artifact_paths: dict[str, str]
    blocked_reasons: list[str]


def run_discover_analyze(
    run_dir: Path,
    *,
    candidate_ids: Iterable[str] | None = None,
    all_evaluated: bool = False,
    human_notes: str | None = None,
    nat_workflow_config: Path | None = None,
    nat_executor: NatWorkflowExecutorProtocol | None = None,
) -> DiscoveryAnalysisResult:
    """Run mandatory NAT analysis and load schema-valid output artifacts.

    If ``candidate_ids`` is omitted, all candidates in the candidate store are
    included so every attempt receives a solution-memory record. ``all_evaluated``
    narrows that default to evaluated attempts only.
    """
    run_dir = Path(run_dir)
    selected_nodes = _analysis_selection(
        run_dir,
        candidate_ids=list(candidate_ids or []),
        all_evaluated=all_evaluated,
    )
    hidden_seed_ids = _hidden_promotion_seed_ids(run_dir)
    analysis_evidence = _analysis_evidence_pack(
        run_dir,
        selected_nodes=selected_nodes,
        hidden_seed_ids=hidden_seed_ids,
    )
    executor = nat_executor or NatWorkflowExecutor()
    output_artifact_ids = [
        "analysis/latest",
        "analysis_summary.json",
        "solution_database.jsonl",
        "solution_database_index.json",
        "nat_trace",
    ]
    nat_results: list[NatWorkflowExecutionResult] = []
    for node in selected_nodes:
        nat_result = executor.run(
            nat_workflow_config or Path("configs/discovery/nat/analyze.yaml"),
            run_dir=run_dir,
            input_artifact_ids=_analysis_input_artifact_ids(analysis_evidence),
            output_artifact_ids=output_artifact_ids,
            proposed_command_or_task="discover-analyze",
            hidden_seed_ids=hidden_seed_ids,
            workflow_input={
                "candidate_ids": [node.node_id],
                "all_evaluated": all_evaluated,
                "human_notes": human_notes,
                "analysis_evidence_pack_ref": _analysis_evidence_pack_ref(analysis_evidence),
                "analysis_evidence_pack_artifact_id": (
                    analysis_evidence.evidence_pack_artifact_id
                ),
                "analysis_evidence_pack_id": analysis_evidence.evidence_pack.evidence_pack_id,
                "analysis_evidence_pack_hash": analysis_evidence.evidence_pack.evidence_pack_hash,
                "analysis_evidence_pack_budget_report": analysis_evidence.budget_report,
            },
        )
        _validate_nat_analysis_evidence_citations(nat_result, analysis_evidence)
        nat_results.append(nat_result)
    nat_result = _merge_nat_analysis_results(nat_results)
    return collect_nat_analysis_result(
        run_dir,
        selected_nodes=selected_nodes,
        nat_result=nat_result,
        analysis_evidence=analysis_evidence,
    )


def _write_analysis_artifacts_for_mock(
    run_dir: Path,
    *,
    candidate_ids: Iterable[str] | None = None,
    all_evaluated: bool = False,
    human_notes: str | None = None,
    analysis_evidence_pack_ref: Mapping[str, Any] | None = None,
) -> DiscoveryAnalysisResult:
    """Write analysis artifacts from explicit inputs.

    This helper is intended for regression executor mocks. Public discovery
    commands must use :func:`run_discover_analyze`, which fails closed unless a
    NAT workflow succeeds first.
    """
    run_dir = Path(run_dir)
    selected_nodes = _analysis_selection(
        run_dir,
        candidate_ids=list(candidate_ids or []),
        all_evaluated=all_evaluated,
    )
    hidden_seed_ids = _hidden_promotion_seed_ids(run_dir)
    store = DiscoveryArtifactStore(run_dir)
    tree_store = (
        ExperimentTreeStore(run_dir) if (run_dir / "experiment_tree.json").exists() else None
    )
    created_at = datetime.now(UTC).isoformat()

    candidate_results: list[DiscoveryAnalysisCandidateResult] = []
    for node in selected_nodes:
        loaded = _load_candidate_artifacts(node, run_dir=run_dir, tree_store=tree_store)
        report = _build_analysis_report(
            loaded,
            created_at=created_at,
            hidden_seed_ids=hidden_seed_ids,
            human_notes=human_notes,
            analysis_evidence_pack_ref=analysis_evidence_pack_ref,
        )
        relative_dir = Path("analysis") / _safe_path_id(node.node_id)
        analysis_report_path = store.write_json(
            relative_dir / "analysis_report.json",
            report,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )
        markdown = _redact_hidden_details(
            _render_markdown_report(report),
            hidden_seed_ids,
        )
        _assert_no_hidden_detail_leaks(markdown, hidden_seed_ids, artifact_name="report.md")
        markdown_report_path = store.path_for(relative_dir / "report.md")
        markdown_report_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_report_path.write_text(markdown, encoding="utf-8")

        solution_record = _build_solution_record(
            loaded,
            report=report,
            created_at=created_at,
            analysis_report_path=analysis_report_path,
            markdown_report_path=markdown_report_path,
            hidden_seed_ids=hidden_seed_ids,
            analysis_evidence_pack_ref=analysis_evidence_pack_ref,
        )
        candidate_results.append(
            DiscoveryAnalysisCandidateResult(
                candidate_id=node.node_id,
                report=report,
                analysis_report_path=analysis_report_path,
                markdown_report_path=markdown_report_path,
                solution_record=solution_record,
            )
        )

    solution_database = append_solution_database_records(
        run_dir,
        [result.solution_record for result in candidate_results],
        hidden_seed_ids=hidden_seed_ids,
    )
    summary_path = _write_analysis_summary(
        run_dir,
        candidate_results,
        solution_database,
        hidden_seed_ids=hidden_seed_ids,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
    )
    return DiscoveryAnalysisResult(
        run_dir=run_dir,
        candidate_results=candidate_results,
        summary_path=summary_path,
        solution_database=solution_database,
    )


def collect_nat_analysis_result(
    run_dir: Path,
    *,
    selected_nodes: list[RunnerNode],
    nat_result: NatWorkflowExecutionResult,
    analysis_evidence: AnalysisEvidencePackBuildResult | None = None,
) -> DiscoveryAnalysisResult:
    """Load NAT-produced analysis artifacts into the public result shape."""
    run_dir = Path(run_dir)
    candidate_results: list[DiscoveryAnalysisCandidateResult] = []
    tree_store = (
        ExperimentTreeStore(run_dir) if (run_dir / "experiment_tree.json").exists() else None
    )
    hidden_seed_ids = _hidden_promotion_seed_ids(run_dir)
    analysis_evidence_pack_ref = (
        _analysis_evidence_pack_ref(analysis_evidence)
        if analysis_evidence is not None
        else None
    )
    for node in selected_nodes:
        relative_dir = Path("analysis") / _safe_path_id(node.node_id)
        analysis_report_path = run_dir / relative_dir / "analysis_report.json"
        markdown_report_path = run_dir / relative_dir / "report.md"
        if not analysis_report_path.exists():
            raise ValueError(f"NAT analysis omitted report artifact: {analysis_report_path}")
        if not markdown_report_path.exists():
            raise ValueError(f"NAT analysis omitted markdown artifact: {markdown_report_path}")
        report = read_json_artifact(analysis_report_path, AnalysisReport)
        loaded = _load_candidate_artifacts(node, run_dir=run_dir, tree_store=tree_store)
        _assert_report_authority_matches_artifacts(
            report,
            loaded,
            hidden_seed_ids=hidden_seed_ids,
            analysis_evidence_pack_ref=analysis_evidence_pack_ref,
        )
        records = [
            record
            for record in load_solution_database(run_dir)
            if record.candidate_id == node.node_id
            and report.analysis_report_id in record.analysis_report_ids
        ]
        if not records:
            raise ValueError(f"NAT analysis omitted solution record for {node.node_id}")
        candidate_results.append(
            DiscoveryAnalysisCandidateResult(
                candidate_id=node.node_id,
                report=report,
                analysis_report_path=analysis_report_path,
                markdown_report_path=markdown_report_path,
                solution_record=records[-1],
            )
        )

    summary_path = run_dir / "analysis_summary.json"
    if not summary_path.exists():
        raise ValueError("NAT analysis omitted analysis_summary.json")
    database_path = run_dir / "solution_database.jsonl"
    index_path = run_dir / "solution_database_index.json"
    all_records = load_solution_database(run_dir)
    solution_database = SolutionDatabaseWriteResult(
        database_path=database_path,
        index_path=index_path,
        appended_records=[result.solution_record for result in candidate_results],
        all_records=all_records,
    )
    return DiscoveryAnalysisResult(
        run_dir=run_dir,
        candidate_results=candidate_results,
        summary_path=summary_path,
        solution_database=solution_database,
        analysis_evidence_pack_path=(
            analysis_evidence.evidence_pack_path if analysis_evidence is not None else None
        ),
        analysis_evidence_pack_artifact_id=(
            analysis_evidence.evidence_pack_artifact_id
            if analysis_evidence is not None
            else None
        ),
        analysis_evidence_pack_id=(
            analysis_evidence.evidence_pack.evidence_pack_id
            if analysis_evidence is not None
            else None
        ),
        analysis_evidence_pack_hash=(
            analysis_evidence.evidence_pack.evidence_pack_hash
            if analysis_evidence is not None
            else None
        ),
        analysis_evidence_budget_report=(
            analysis_evidence.budget_report if analysis_evidence is not None else None
        ),
        nat_result=nat_result,
    )


def _analysis_selection(
    run_dir: Path,
    *,
    candidate_ids: list[str],
    all_evaluated: bool,
) -> list[RunnerNode]:
    candidate_store = CandidateStore(run_dir)
    if not candidate_store.nodes:
        raise ValueError(f"candidate store is empty: {candidate_store.path}")
    selected_nodes = _select_nodes(
        candidate_store.nodes,
        candidate_ids=candidate_ids,
        all_evaluated=all_evaluated,
    )
    if not selected_nodes:
        raise ValueError("no candidates matched the requested analysis selection")
    return selected_nodes


def _analysis_input_artifact_ids(
    analysis_evidence: AnalysisEvidencePackBuildResult,
) -> list[str]:
    return [analysis_evidence.evidence_pack_artifact_id]


def _analysis_evidence_pack(
    run_dir: Path,
    *,
    selected_nodes: list[RunnerNode],
    hidden_seed_ids: Iterable[int],
) -> AnalysisEvidencePackBuildResult:
    analysis_findings_budget, recent_attempts_budget = _analysis_context_budgets(run_dir)
    return AnalysisEvidenceMemory(
        analysis_findings_budget=analysis_findings_budget,
        recent_attempts_budget=recent_attempts_budget,
    ).build_and_write(
        run_dir=run_dir,
        nodes=selected_nodes,
        hidden_seed_ids=hidden_seed_ids,
    )


def _analysis_context_budgets(
    run_dir: Path,
) -> tuple[DiscoveryContextBudgetConfig, DiscoveryContextBudgetConfig]:
    fallback_analysis = DiscoveryContextBudgetConfig(
        max_items=16,
        max_chars_per_item=1500,
        max_total_chars=12000,
        max_bytes=64 * 1024,
    )
    fallback_recent = DiscoveryContextBudgetConfig(
        max_items=16,
        max_chars_per_item=1000,
        max_total_chars=8000,
        max_bytes=48 * 1024,
    )
    summary = _load_json_dict(Path(run_dir) / "run_summary.json")
    config_path = summary.get("discovery_config") if isinstance(summary, Mapping) else None
    if not isinstance(config_path, str):
        return fallback_analysis, fallback_recent
    try:
        discovery_config = load_discovery_config(Path(config_path))
    except Exception:
        return fallback_analysis, fallback_recent
    budgets = discovery_config.context_budgets
    return (
        budgets.get("analysis_findings", fallback_analysis),
        budgets.get("recent_attempts", fallback_recent),
    )


def _analysis_evidence_pack_ref(
    analysis_evidence: AnalysisEvidencePackBuildResult,
) -> dict[str, Any]:
    pack = analysis_evidence.evidence_pack
    return {
        "analysis_evidence_pack_artifact_id": analysis_evidence.evidence_pack_artifact_id,
        "evidence_pack_id": pack.evidence_pack_id,
        "evidence_pack_hash": pack.evidence_pack_hash,
        "hash_basis": pack.hash_basis,
        "section_count": len(pack.sections),
        "budget_report": analysis_evidence.budget_report,
    }


def _validate_nat_analysis_evidence_citations(
    nat_result: NatWorkflowExecutionResult,
    analysis_evidence: AnalysisEvidencePackBuildResult,
) -> None:
    expected_artifact_id = analysis_evidence.evidence_pack_artifact_id
    expected_id = analysis_evidence.evidence_pack.evidence_pack_id
    expected_hash = analysis_evidence.evidence_pack.evidence_pack_hash
    for trace in nat_result.traces:
        if expected_artifact_id not in trace.input_artifact_ids:
            raise ValueError(
                f"NAT analysis trace did not cite analysis evidence pack: {trace.trace_id}"
            )
        if trace.telemetry.get("analysis_evidence_pack_id") != expected_id:
            raise ValueError(
                f"NAT analysis trace did not cite analysis_evidence_pack_id: "
                f"{trace.trace_id}"
            )
        if trace.telemetry.get("analysis_evidence_pack_hash") != expected_hash:
            raise ValueError(
                f"NAT analysis trace did not cite analysis_evidence_pack_hash: "
                f"{trace.trace_id}"
            )


def _merge_nat_analysis_results(
    nat_results: list[NatWorkflowExecutionResult],
) -> NatWorkflowExecutionResult:
    if not nat_results:
        raise ValueError("NAT analysis produced no workflow results")
    first = nat_results[0]
    traces = [trace for result in nat_results for trace in result.traces]
    return NatWorkflowExecutionResult(
        workflow_config_path=first.workflow_config_path,
        run_dir=first.run_dir,
        output_artifact_ids=list(first.output_artifact_ids),
        traces=traces,
        trace_path=nat_results[-1].trace_path,
    )


def _select_nodes(
    nodes: list[RunnerNode],
    *,
    candidate_ids: list[str],
    all_evaluated: bool,
) -> list[RunnerNode]:
    if candidate_ids:
        by_id = {node.node_id: node for node in nodes}
        missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in by_id]
        if missing:
            raise ValueError(f"unknown candidate ids: {missing}")
        return [by_id[candidate_id] for candidate_id in candidate_ids]
    if all_evaluated:
        return [node for node in nodes if node.evaluated]
    return list(nodes)


def _load_candidate_artifacts(
    node: RunnerNode,
    *,
    run_dir: Path,
    tree_store: ExperimentTreeStore | None,
) -> _LoadedCandidateArtifacts:
    blocked: list[str] = []
    artifact_paths = _node_artifact_paths(node, run_dir)
    score_raw = _load_json_dict(node.score_path)
    score = _load_model(node.score_path, DiscoveryScore)
    if node.evaluated and score is None:
        blocked.append("missing_or_invalid_score")

    candidate_record = _load_model(node.candidate_record_path, CandidateRecord)
    if node.evaluated and candidate_record is None:
        blocked.append("missing_or_invalid_candidate_record")

    review_record = _load_review_record(score)
    if score is not None and score.artifacts.get("review_record") and review_record is None:
        blocked.append("missing_or_invalid_review_record")

    gate_results = _load_gate_results(score)
    experiment_nodes = (
        tree_store.nodes_for_candidate(node.node_id) if tree_store is not None else []
    )
    return _LoadedCandidateArtifacts(
        node=node,
        score=score,
        score_raw=score_raw,
        candidate_record=candidate_record,
        review_record=review_record,
        gate_results=gate_results,
        experiment_nodes=experiment_nodes,
        artifact_paths=artifact_paths,
        blocked_reasons=blocked,
    )


def _ts1_claim_gate(loaded: _LoadedCandidateArtifacts) -> dict[str, Any]:
    score = loaded.score
    if score is None or score.scenario != "test_structure_1":
        return {"required": False}
    if not _is_ts1_representation_ranking_report(loaded):
        return {"required": False}
    readiness = _load_ts1_readiness(score)
    if readiness is None:
        raise ValueError(
            "TS1 representation-ranking reports require a ts1_readiness artifact "
            "or an explicit interface-only limitation label"
        )
    if not readiness.get("required", False):
        raise ValueError("TS1 readiness artifact does not mark TS1 readiness as required")
    claim_scope = readiness.get("claim_scope")
    limitation_label = readiness.get("limitation_label")
    ranking_allowed = bool(readiness.get("representation_ranking_claim_allowed"))
    if ranking_allowed:
        return {
            "required": True,
            "claim_scope": "representation_ranking",
            "representation_ranking_claim_allowed": True,
            "limitation_label": None,
            "readiness_artifact": score.artifacts.get("ts1_readiness"),
            "checklist": readiness.get("checklist", {}),
        }
    if claim_scope != "interface_only" or not isinstance(limitation_label, str):
        raise ValueError(
            "TS1 readiness artifact must either allow representation ranking or "
            "carry an explicit interface-only limitation label"
        )
    if not limitation_label.strip():
        raise ValueError("TS1 interface-only limitation label must not be empty")
    return {
        "required": True,
        "claim_scope": "interface_only",
        "representation_ranking_claim_allowed": False,
        "limitation_label": limitation_label,
        "readiness_artifact": score.artifacts.get("ts1_readiness"),
        "checklist": readiness.get("checklist", {}),
    }


def _is_ts1_representation_ranking_report(loaded: _LoadedCandidateArtifacts) -> bool:
    record = loaded.candidate_record
    representation = (
        record.policy_search_representation if record is not None else loaded.node.representation
    )
    if representation in _TS1_REPRESENTATION_CLAIM_REPRESENTATIONS:
        return True
    score = loaded.score
    if score is None:
        return False
    for gate in score.gates:
        kind = str(gate.details.get("kind", gate.name))
        if kind in {"ts1_search_ranking", "ts1_validation_ranking"}:
            return True
    return any(
        gate.gate_kind in {"ts1_search_ranking", "ts1_validation_ranking"}
        for gate in loaded.gate_results
    )


def _load_ts1_readiness(score: DiscoveryScore) -> dict[str, Any] | None:
    readiness_path = score.artifacts.get("ts1_readiness")
    if readiness_path is None:
        return None
    return _load_json_dict(readiness_path)


def _build_analysis_report(
    loaded: _LoadedCandidateArtifacts,
    *,
    created_at: str,
    hidden_seed_ids: Iterable[int],
    human_notes: str | None,
    analysis_evidence_pack_ref: Mapping[str, Any] | None = None,
    agent_analysis_notes: Mapping[str, Any] | None = None,
) -> AnalysisReport:
    node = loaded.node
    score = loaded.score
    record = loaded.candidate_record
    status = _candidate_status(loaded)
    baseline = _baseline_comparison_summary(score)
    credible = _credible_scientific_improvement(loaded, status)
    ts1_claim_gate = _ts1_claim_gate(loaded)
    failure_modes = _failure_modes(loaded, credible=credible)
    if (
        ts1_claim_gate.get("required")
        and not ts1_claim_gate.get("representation_ranking_claim_allowed")
    ):
        failure_modes.append(str(ts1_claim_gate["limitation_label"]))
    artifact_citations = _artifact_citations(loaded)
    analysis_evidence_hashes = _analysis_evidence_hashes(analysis_evidence_pack_ref)
    artifact_citations.extend(_analysis_evidence_citations(analysis_evidence_pack_ref))
    diagnosis = _scientific_diagnosis(
        loaded,
        status=status,
        credible=credible,
        baseline=baseline,
    )
    repair_recommendation = _repair_recommendation(loaded, diagnosis)
    diagnosis["ts1_claim_gate"] = ts1_claim_gate
    payload: dict[str, Any] = {
        "analysis_report_id": f"analysis_{_safe_path_id(node.node_id)}",
        "created_at": created_at,
        "candidate_id": node.node_id,
        "hypothesis": _text(record.hypothesis if record is not None else node.hypothesis),
        "implementation_summary": _implementation_summary(loaded),
        "mdp_effects_declaration": _mdp_effects(record),
        "baseline_comparison": baseline,
        "kpi_movement": _kpi_movement(score),
        "statistical_reproducibility_notes": _statistical_notes(loaded, credible),
        "guardrail_status": _guardrail_status(loaded),
        "runtime_memory": _runtime_memory(loaded),
        "failure_modes": failure_modes,
        "scientific_diagnosis": diagnosis,
        "mechanism_plausibility": _mechanism_plausibility(loaded, credible),
        "candidate_status": status,
        "credible_scientific_improvement": credible,
        "artifact_citations": artifact_citations,
        "analysis_hash": "pending",
        "input_score_hashes": {
            **_input_score_hashes(loaded),
            **analysis_evidence_hashes,
        },
        "input_review_hash": _review_hash(loaded.review_record),
        "candidate_record_hash": _candidate_record_hash(record, loaded),
        "review_feedback_summary": _review_feedback_summary(loaded.review_record),
        "human_notes": human_notes,
        "next_experiment_recommendations": _next_experiment_recommendations(
            loaded,
            status,
            credible,
        ),
        "repair_recommendation": repair_recommendation,
        "agent_analysis_notes": (
            dict(agent_analysis_notes) if agent_analysis_notes is not None else None
        ),
    }
    payload = _redact_hidden_details(payload, hidden_seed_ids)
    payload["analysis_hash"] = _stable_hash(
        {key: value for key, value in payload.items() if key != "analysis_hash"}
    )
    return AnalysisReport.model_validate(payload)


def _assert_report_authority_matches_artifacts(
    report: AnalysisReport,
    loaded: _LoadedCandidateArtifacts,
    *,
    hidden_seed_ids: Iterable[int],
    analysis_evidence_pack_ref: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed if a loaded report contradicts deterministic evidence."""
    expected = _build_analysis_report(
        loaded,
        created_at=report.created_at,
        hidden_seed_ids=hidden_seed_ids,
        human_notes=report.human_notes,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
        agent_analysis_notes=report.agent_analysis_notes,
    )
    fields = (
        "candidate_status",
        "baseline_comparison",
        "kpi_movement",
        "credible_scientific_improvement",
        "input_score_hashes",
        "input_review_hash",
        "candidate_record_hash",
    )
    mismatched = [
        field
        for field in fields
        if getattr(report, field) != getattr(expected, field)
    ]
    if mismatched:
        raise ValueError(
            "analysis report deterministic field(s) contradict source artifacts: "
            f"candidate_id={report.candidate_id!r}, fields={mismatched}"
        )


def _build_solution_record(
    loaded: _LoadedCandidateArtifacts,
    *,
    report: AnalysisReport,
    created_at: str,
    analysis_report_path: Path,
    markdown_report_path: Path,
    hidden_seed_ids: Iterable[int],
    analysis_evidence_pack_ref: Mapping[str, Any] | None = None,
) -> SolutionDatabaseRecord:
    node = loaded.node
    record = loaded.candidate_record
    score = loaded.score
    review = loaded.review_record
    prompt_ids, task_packet_id = _prompt_and_task_packet_ids(record, review)
    artifact_paths = {
        **loaded.artifact_paths,
        "analysis_report": str(analysis_report_path),
        "analysis_markdown": str(markdown_report_path),
    }
    if analysis_evidence_pack_ref:
        artifact_id = analysis_evidence_pack_ref.get("analysis_evidence_pack_artifact_id")
        if isinstance(artifact_id, str) and artifact_id.strip():
            artifact_paths["analysis_evidence_pack"] = artifact_id
    solution_record_id = f"solution_{_safe_path_id(node.node_id)}_{_stable_hash(created_at)[:12]}"
    payload: dict[str, Any] = {
        "solution_record_id": solution_record_id,
        "candidate_id": node.node_id,
        "candidate_status": report.candidate_status,
        "family": _text(record.family if record is not None else node.family),
        "representation": _text(
            record.representation if record is not None else node.representation
        ),
        "hypothesis": report.hypothesis,
        "idea_ids": _idea_ids(record, node),
        "lineage": _lineage(record, node),
        "prompt_ids": prompt_ids,
        "task_packet_id": task_packet_id,
        "review_record_ids": [review.review_id] if review is not None else [],
        "evaluation_gate_result_ids": [gate.gate_result_id for gate in loaded.gate_results],
        "analysis_report_ids": [report.analysis_report_id],
        "code_config_hashes": _code_config_hashes(record, review),
        "artifact_paths": artifact_paths,
        "seed_redacted_summary": _seed_redacted_summary(loaded),
        "diagnosis_summary": _solution_diagnosis_summary(report),
        "created_at": created_at,
        "updated_at": created_at,
        "record_hash": "pending",
        "failure_category": _failure_category(score, node),
        "interesting_failure_tags": _interesting_failure_tags(loaded, report),
        "repair_recommendation": report.repair_recommendation,
        "promotion_review_id": _promotion_review_id(loaded),
    }
    payload = _redact_hidden_details(payload, hidden_seed_ids)
    payload["record_hash"] = stable_record_hash(
        {k: v for k, v in payload.items() if k != "record_hash"}
    )
    return SolutionDatabaseRecord.model_validate(payload)


def _write_analysis_summary(
    run_dir: Path,
    candidate_results: list[DiscoveryAnalysisCandidateResult],
    solution_database: SolutionDatabaseWriteResult,
    *,
    hidden_seed_ids: Iterable[int],
    analysis_evidence_pack_ref: Mapping[str, Any] | None = None,
) -> Path:
    status_counts = Counter(result.report.candidate_status for result in candidate_results)
    failure_counts = Counter(
        result.solution_record.failure_category
        for result in candidate_results
        if result.solution_record.failure_category is not None
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "run_dir": str(run_dir),
        "candidate_count": len(candidate_results),
        "analyzed_candidate_ids": [result.candidate_id for result in candidate_results],
        "analysis_report_paths": [str(result.analysis_report_path) for result in candidate_results],
        "markdown_report_paths": [str(result.markdown_report_path) for result in candidate_results],
        "solution_database_path": str(solution_database.database_path),
        "solution_database_index_path": str(solution_database.index_path),
        "status_counts": dict(sorted(status_counts.items())),
        "failure_category_counts": dict(sorted(failure_counts.items())),
        "candidate_groups": _candidate_groups(candidate_results),
        "analysis_evidence_pack_ref": dict(analysis_evidence_pack_ref or {}),
    }
    payload = _redact_hidden_details(payload, hidden_seed_ids)
    store = DiscoveryArtifactStore(run_dir)
    return store.write_json(
        "analysis_summary.json",
        payload,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _candidate_groups(
    candidate_results: list[DiscoveryAnalysisCandidateResult],
) -> dict[str, list[str]]:
    groups = {
        "winners": [],
        "losers": [],
        "near_misses": [],
        "review_rejects": [],
        "static_failures": [],
        "timeouts": [],
        "memory_failures": [],
        "reward_hacking_or_semantic_failures": [],
        "interesting_failures": [],
    }
    for result in candidate_results:
        status = result.report.candidate_status
        failure_category = result.solution_record.failure_category
        candidate_id = result.candidate_id
        if status in {"search_win", "validation_win", "stress_win", "promotion_candidate"}:
            groups["winners"].append(candidate_id)
        if status == "valid_but_worse":
            groups["losers"].append(candidate_id)
        if (
            status in {"search_win", "validation_win"}
            and not result.report.credible_scientific_improvement
        ):
            groups["near_misses"].append(candidate_id)
        if status == "review_rejected":
            groups["review_rejects"].append(candidate_id)
        if status == "static_failed":
            groups["static_failures"].append(candidate_id)
        if failure_category == "timeout":
            groups["timeouts"].append(candidate_id)
        if failure_category == "memory_budget_exceeded":
            groups["memory_failures"].append(candidate_id)
        if failure_category in {
            "semantic_drift",
            "future_randomness_leakage",
            "hidden_seed_access",
        }:
            groups["reward_hacking_or_semantic_failures"].append(candidate_id)
        if result.solution_record.interesting_failure_tags:
            groups["interesting_failures"].append(candidate_id)
    return {key: sorted(values) for key, values in groups.items()}


def _candidate_status(loaded: _LoadedCandidateArtifacts) -> CandidateStatus:
    score = loaded.score
    review = loaded.review_record
    if review is not None and review.review_status in {"rejected", "blocked"}:
        return "review_rejected"
    if score is None:
        return "generated"
    if score.status == "failed":
        category = score.failure_category
        if category in _STATIC_FAILURE_CATEGORIES:
            return "static_failed"
        return "interesting_failure"
    if not _better_than_baseline(score):
        return "valid_but_worse"
    if score.seed_split == "promotion":
        return "promotion_candidate"
    if score.seed_split == "validation":
        return "validation_win"
    if _has_stress_evidence(loaded):
        return "stress_win"
    return "search_win"


def _credible_scientific_improvement(
    loaded: _LoadedCandidateArtifacts,
    status: CandidateStatus,
) -> bool:
    if status != "promotion_candidate":
        return False
    score = loaded.score
    review = loaded.review_record
    if score is None or not _better_than_baseline(score):
        return False
    if not _has_trivial_baseline_anchor(score):
        return False
    if review is None or review.review_status != "accepted":
        return False
    ts1_claim_gate = _ts1_claim_gate(loaded)
    if (
        ts1_claim_gate.get("required")
        and not ts1_claim_gate.get("representation_ranking_claim_allowed")
    ):
        return False
    if not any(
        node.node_type == "ablation" and node.status == "passed" for node in loaded.experiment_nodes
    ):
        return False
    if not any(
        node.node_type in {"replication", "aggregation"}
        and node.status == "passed"
        and node.seed_split == "promotion"
        for node in loaded.experiment_nodes
    ):
        return False
    if not score.baseline_comparisons:
        return False
    return all(
        comparison.common_random_numbers or comparison.reason
        for comparison in score.baseline_comparisons
    )


def _baseline_comparison_summary(score: DiscoveryScore | None) -> dict[str, Any]:
    if score is None or not score.baseline_comparisons:
        return {
            "status": "missing",
            "better_than_baseline": False,
            "better_than_trivial_policy": False,
            "improvement_claim_anchor": "missing_baseline_comparisons",
            "comparisons": [],
            "configured_baseline_comparisons": [],
            "trivial_policy_comparisons": [],
        }
    comparisons = [comparison.model_dump(mode="json") for comparison in score.baseline_comparisons]
    configured = [
        comparison
        for comparison in comparisons
        if not _is_trivial_baseline_id(str(comparison["baseline_id"]))
    ]
    trivial = [
        comparison
        for comparison in comparisons
        if _is_trivial_baseline_id(str(comparison["baseline_id"]))
    ]
    configured_source = configured or comparisons
    best = min(configured_source, key=lambda item: float(item["delta_mean_total_cost"]))
    best_trivial = (
        min(trivial, key=lambda item: float(item["delta_mean_total_cost"])) if trivial else None
    )
    better_than_baseline = bool(configured and float(best["delta_mean_total_cost"]) < 0)
    better_than_trivial = (
        best_trivial is not None and float(best_trivial["delta_mean_total_cost"]) < 0
    )
    return {
        "status": "present",
        "better_than_baseline": better_than_baseline,
        "better_than_trivial_policy": better_than_trivial,
        "improvement_claim_anchor": (
            "configured_and_trivial"
            if better_than_baseline and better_than_trivial
            else "configured_only"
            if better_than_baseline
            else "trivial_only"
            if better_than_trivial
            else "not_improved"
        ),
        "best_delta_mean_total_cost": best["delta_mean_total_cost"],
        "best_percent_delta_mean_total_cost": best["percent_delta_mean_total_cost"],
        "best_trivial_delta_mean_total_cost": (
            best_trivial["delta_mean_total_cost"] if best_trivial is not None else None
        ),
        "configured_baseline_comparisons": configured,
        "trivial_policy_comparisons": trivial,
        "comparisons": comparisons,
    }


def _better_than_baseline(score: DiscoveryScore) -> bool:
    configured = [
        comparison
        for comparison in score.baseline_comparisons
        if not _is_trivial_baseline_id(comparison.baseline_id)
    ]
    return any(comparison.delta_mean_total_cost < 0 for comparison in configured)


def _has_trivial_baseline_anchor(score: DiscoveryScore) -> bool:
    return any(
        _is_trivial_baseline_id(comparison.baseline_id) for comparison in score.baseline_comparisons
    )


def _is_trivial_baseline_id(baseline_id: str) -> bool:
    normalized = baseline_id.lower()
    return any(marker in normalized for marker in _TRIVIAL_BASELINE_MARKERS)


def _has_stress_evidence(loaded: _LoadedCandidateArtifacts) -> bool:
    score = loaded.score
    if score is None:
        return False
    gate_names = {gate.name for gate in score.gates}
    gate_names.update(node.gate_name for node in loaded.experiment_nodes if node.gate_name)
    return any("ts2" in str(name).lower() or "stress" in str(name).lower() for name in gate_names)


def _failure_modes(loaded: _LoadedCandidateArtifacts, *, credible: bool) -> list[str]:
    modes = list(loaded.blocked_reasons)
    score = loaded.score
    if score is not None and score.failure_category is not None:
        modes.append(str(score.failure_category))
    if score is not None and score.failure_reason:
        modes.append(score.failure_reason)
    for node in loaded.experiment_nodes:
        if node.status in {"failed", "blocked", "rejected"}:
            modes.append(f"{node.node_type}:{node.status}:{node.failure_category or 'no_category'}")
    if not credible:
        modes.extend(_missing_credible_evidence(loaded))
    return sorted(dict.fromkeys(mode for mode in modes if mode))


def _missing_credible_evidence(loaded: _LoadedCandidateArtifacts) -> list[str]:
    missing: list[str] = []
    if loaded.score is None or loaded.score.seed_split != "promotion":
        missing.append("no_held_out_promotion_evidence")
    if loaded.review_record is None or loaded.review_record.review_status != "accepted":
        missing.append("no_accepted_review_record")
    if loaded.score is None or not _has_trivial_baseline_anchor(loaded.score):
        missing.append("no_trivial_policy_baseline_comparison")
    if not any(
        node.node_type == "ablation" and node.status == "passed" for node in loaded.experiment_nodes
    ):
        missing.append("no_passed_ablation_evidence")
    if not any(
        node.node_type in {"replication", "aggregation"} and node.status == "passed"
        for node in loaded.experiment_nodes
    ):
        missing.append("no_passed_replication_or_aggregation_evidence")
    return missing


def _artifact_citations(loaded: _LoadedCandidateArtifacts) -> list[str]:
    citations = [path for path in loaded.artifact_paths.values() if path]
    citations.extend(gate.gate_result_id for gate in loaded.gate_results)
    citations.extend(node.node_id for node in loaded.experiment_nodes)
    return sorted(dict.fromkeys(citations or [f"candidate_store:{loaded.node.node_id}"]))


def _analysis_evidence_citations(
    analysis_evidence_pack_ref: Mapping[str, Any] | None,
) -> list[str]:
    if not analysis_evidence_pack_ref:
        return []
    artifact_id = analysis_evidence_pack_ref.get("analysis_evidence_pack_artifact_id")
    evidence_hash = analysis_evidence_pack_ref.get("evidence_pack_hash")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        return []
    if isinstance(evidence_hash, str) and evidence_hash.strip():
        return [f"{artifact_id}#{evidence_hash}"]
    return [artifact_id]


def _analysis_evidence_hashes(
    analysis_evidence_pack_ref: Mapping[str, Any] | None,
) -> dict[str, str]:
    if not analysis_evidence_pack_ref:
        return {}
    artifact_id = analysis_evidence_pack_ref.get("analysis_evidence_pack_artifact_id")
    evidence_hash = analysis_evidence_pack_ref.get("evidence_pack_hash")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        return {}
    if not isinstance(evidence_hash, str) or not evidence_hash.strip():
        return {}
    return {artifact_id: evidence_hash}


def _implementation_summary(loaded: _LoadedCandidateArtifacts) -> str:
    node = loaded.node
    record = loaded.candidate_record
    mutation_scope = record.mutation_scope if record is not None else []
    return (
        f"{node.family}/{node.representation} candidate from {node.source_kind} "
        f"source with mutation kind {node.mutation_kind}; mutation scope: "
        f"{', '.join(mutation_scope) if mutation_scope else 'not recorded'}."
    )


def _mdp_effects(record: CandidateRecord | None) -> dict[str, Any]:
    declaration = record.mdp_declaration if record is not None else {}
    declared_changes: list[str] = []
    if isinstance(declaration, Mapping):
        for key, value in declaration.items():
            if isinstance(value, Mapping) and value.get("changes"):
                declared_changes.append(str(key))
    return {
        "declaration": declaration,
        "declared_changes": declared_changes,
        "simulator_semantics_changed": False,
    }


def _kpi_movement(score: DiscoveryScore | None) -> dict[str, Any]:
    if score is None:
        return {"status": "missing_score", "metrics": {}}
    return {
        "status": score.status,
        "primary_metric": score.primary_metric,
        "primary_metric_value": score.metrics.get(score.primary_metric),
        "metrics": score.metrics,
    }


def _statistical_notes(loaded: _LoadedCandidateArtifacts, credible: bool) -> str:
    if credible:
        return (
            "Held-out promotion evidence, accepted review, ablation, and "
            "replication/aggregation artifacts are present; human review remains required."
        )
    score = loaded.score
    split = score.seed_split if score is not None else "not_evaluated"
    return (
        f"Evidence tier is {split}; better score, when present, is not treated as "
        "credible scientific improvement without held-out, review, reproducibility, "
        "and ablation evidence."
    )


def _guardrail_status(loaded: _LoadedCandidateArtifacts) -> str:
    score = loaded.score
    if score is None:
        return "blocked_missing_score"
    if score.status == "failed":
        return f"failed:{score.failure_category or 'unknown'}"
    guardrail_results = [
        gate.guardrail_results for gate in loaded.gate_results if gate.guardrail_results is not None
    ]
    if not guardrail_results:
        return "passed_or_not_reported"
    if any(result.get("hard_governance_failure") for result in guardrail_results):
        return "failed_governance_guardrail"
    return "passed"


def _runtime_memory(loaded: _LoadedCandidateArtifacts) -> dict[str, Any]:
    score = loaded.score
    node = loaded.node
    return {
        "runtime_sec": score.runtime_sec if score is not None else node.runtime_sec,
        "peak_memory_bytes": (
            score.peak_memory_bytes if score is not None else node.peak_memory_bytes
        ),
        "hardware": score.hardware if score is not None else {},
    }


def _scientific_diagnosis(
    loaded: _LoadedCandidateArtifacts,
    *,
    status: CandidateStatus,
    credible: bool,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    score = loaded.score
    category = _diagnosis_category(loaded, status, credible, baseline)
    repair_route = _repair_route_for_category(category, status)
    return {
        "schema_version": 1,
        "category": category,
        "candidate_status": status,
        "evidence_tier": score.seed_split if score is not None else "not_evaluated",
        "gate_status": score.status if score is not None else "missing_score",
        "failure_category": _failure_category(score, loaded.node),
        "primary_metric": score.primary_metric if score is not None else "mean_total_cost",
        "primary_metric_value": (
            score.metrics.get(score.primary_metric) if score is not None else None
        ),
        "baseline_anchor": baseline.get("improvement_claim_anchor"),
        "has_configured_baseline": bool(baseline.get("configured_baseline_comparisons")),
        "has_trivial_policy_baseline": bool(baseline.get("trivial_policy_comparisons")),
        "better_than_configured_baseline": bool(baseline.get("better_than_baseline")),
        "better_than_trivial_policy": bool(baseline.get("better_than_trivial_policy")),
        "credible_scientific_improvement": credible,
        "reward_hacking_or_semantic_risk": _reward_hacking_or_semantic_risk(loaded),
        "kpi_tradeoff_flags": _kpi_tradeoff_flags(score),
        "repair_route": repair_route,
        "repair_priority": _repair_priority(category, loaded),
        "rationale": _diagnosis_rationale(category, baseline),
    }


def _diagnosis_category(
    loaded: _LoadedCandidateArtifacts,
    status: CandidateStatus,
    credible: bool,
    baseline: dict[str, Any],
) -> str:
    if credible:
        return "credible_scientific_improvement"
    category = _failure_category(loaded.score, loaded.node)
    if status in {"review_rejected", "static_failed"}:
        return "pre_simulation_rejection"
    if category in {"semantic_drift", "future_randomness_leakage", "hidden_seed_access"}:
        return "reward_hacking_or_semantic_violation"
    if status == "interesting_failure":
        return "interesting_failure"
    if status in {"search_win", "validation_win", "stress_win", "promotion_candidate"}:
        if not baseline.get("trivial_policy_comparisons"):
            return "better_score_missing_trivial_anchor"
        return "preliminary_better_score"
    if status == "valid_but_worse":
        return "valid_but_worse"
    return "not_evaluated_or_blocked"


def _repair_route_for_category(category: str, status: CandidateStatus) -> str:
    if category == "credible_scientific_improvement":
        return "human_review_promotion_package"
    if category in {
        "pre_simulation_rejection",
        "interesting_failure",
        "reward_hacking_or_semantic_violation",
    }:
        return "targeted_repair_before_new_candidate"
    if category in {"preliminary_better_score", "better_score_missing_trivial_anchor"}:
        return "add_missing_evidence_before_claim"
    if status == "valid_but_worse":
        return "retain_negative_evidence"
    return "evaluate_or_record_blocker"


def _repair_priority(category: str, loaded: _LoadedCandidateArtifacts) -> str:
    if category == "credible_scientific_improvement":
        return "none"
    if category == "reward_hacking_or_semantic_violation":
        return "blocked"
    if category in {"pre_simulation_rejection", "interesting_failure"}:
        return "high" if loaded.node.mutation_kind != "repair" else "medium"
    if category in {"preliminary_better_score", "better_score_missing_trivial_anchor"}:
        return "medium"
    if category == "valid_but_worse":
        return "low"
    return "medium"


def _diagnosis_rationale(category: str, baseline: dict[str, Any]) -> str:
    if category == "credible_scientific_improvement":
        return "Held-out, baseline, trivial-policy, ablation, and replication evidence are present."
    if category == "better_score_missing_trivial_anchor":
        return (
            "Configured-baseline improvement is present but trivial-policy comparison is missing."
        )
    if category == "preliminary_better_score":
        return "Candidate improved a configured baseline but lacks full promotion evidence."
    if category == "valid_but_worse":
        return "Candidate passed gates but did not improve the configured baseline."
    if category == "reward_hacking_or_semantic_violation":
        return "Failure category indicates simulator-contract, seed, or semantic-boundary risk."
    if category == "pre_simulation_rejection":
        return "Review or static gates rejected the candidate before simulation."
    if category == "interesting_failure":
        return "Failure is retained for targeted repair or selector context."
    return f"Evidence anchor is {baseline.get('improvement_claim_anchor', 'unknown')}."


def _reward_hacking_or_semantic_risk(loaded: _LoadedCandidateArtifacts) -> bool:
    category = _failure_category(loaded.score, loaded.node)
    return category in {"semantic_drift", "future_randomness_leakage", "hidden_seed_access"}


def _kpi_tradeoff_flags(score: DiscoveryScore | None) -> dict[str, bool]:
    if score is None:
        return {}
    metrics = score.metrics
    return {
        "fill_rate_below_one": float(metrics.get("fill_rate", 1.0)) < 1.0,
        "service_level_below_one": float(metrics.get("service_level", 1.0)) < 1.0,
        "lost_sales_positive": float(metrics.get("lost_sales", 0.0)) > 0.0,
        "working_capital_reported": "working_capital" in metrics,
        "risk_metrics_reported": "var_95" in metrics and "cvar_95" in metrics,
    }


def _repair_recommendation(
    loaded: _LoadedCandidateArtifacts,
    diagnosis: dict[str, Any],
) -> dict[str, Any] | None:
    route = diagnosis.get("repair_route")
    if route not in {
        "targeted_repair_before_new_candidate",
        "add_missing_evidence_before_claim",
        "evaluate_or_record_blocker",
    }:
        return None
    record = loaded.candidate_record
    review = loaded.review_record
    _, task_packet_id = _prompt_and_task_packet_ids(record, review)
    recommended_actions = {
        "targeted_repair_before_new_candidate": [
            "create repair task packet from current failure category",
            "keep mutation scope candidate-local",
            "rerun review/static gates before simulation",
        ],
        "add_missing_evidence_before_claim": [
            "add trivial-policy comparison if absent",
            "run ablation and replication evidence before promotion claims",
            "keep final claim on simulator mean_total_cost and configured KPIs",
        ],
        "evaluate_or_record_blocker": [
            "run discover-evaluate or record the blocking artifact reason",
        ],
    }[str(route)]
    return {
        "schema_version": 1,
        "route": route,
        "priority": diagnosis.get("repair_priority"),
        "target_candidate_id": loaded.node.node_id,
        "task_packet_id": task_packet_id,
        "parent_ids": [loaded.node.node_id],
        "failure_category": diagnosis.get("failure_category"),
        "candidate_local_only": True,
        "forbidden_changes": [
            "simulator",
            "graph_or_config_schema",
            "demand_or_lead_time_process",
            "cost_reward_kpi_semantics",
            "rollout_or_transition_semantics",
        ],
        "recommended_actions": recommended_actions,
    }


def _solution_diagnosis_summary(report: AnalysisReport) -> dict[str, Any]:
    diagnosis = report.scientific_diagnosis
    return {
        "analysis_report_id": report.analysis_report_id,
        "category": diagnosis.get("category"),
        "repair_route": diagnosis.get("repair_route"),
        "repair_priority": diagnosis.get("repair_priority"),
        "credible_scientific_improvement": report.credible_scientific_improvement,
        "baseline_anchor": diagnosis.get("baseline_anchor"),
    }


def _mechanism_plausibility(
    loaded: _LoadedCandidateArtifacts,
    credible: bool,
) -> str:
    if credible:
        return "plausible_with_held_out_and_ablation_support"
    if loaded.score is not None and _better_than_baseline(loaded.score):
        return "preliminary_better_score_without_full_promotion_evidence"
    if loaded.score is not None and loaded.score.status == "failed":
        return "not_supported_due_to_failed_gate"
    return "blocked_or_not_yet_supported"


def _next_experiment_recommendations(
    loaded: _LoadedCandidateArtifacts,
    status: CandidateStatus,
    credible: bool,
) -> list[str]:
    if credible:
        return ["human_review_promotion_package"]
    if status in {"search_win", "validation_win"}:
        return ["run_held_out_promotion_gate", "add_ablation_and_replication_evidence"]
    if status == "valid_but_worse":
        return ["retain_as_negative_evidence", "consider_selector_diversity_use_only"]
    if status in {"review_rejected", "static_failed"}:
        return ["repair_candidate_with_same_task_packet_before_simulation"]
    if loaded.score is None:
        return ["run_discover_evaluate_or_record_blocking_reason"]
    return ["retain_failure_for_selector_context"]


def _review_feedback_summary(review: ReviewRecord | None) -> dict[str, Any] | None:
    if review is None:
        return None
    return {
        "review_id": review.review_id,
        "review_status": review.review_status,
        "failure_categories": review.failure_categories,
        "candidate_metadata_complete": review.candidate_metadata_complete,
        "no_simulator_semantic_changes": review.no_simulator_semantic_changes,
        "no_evaluator_loopholes": review.no_evaluator_loopholes,
        "no_hidden_seed_access": review.no_hidden_seed_access,
        "no_hidden_cpu_sync": review.no_hidden_cpu_sync,
    }


def _input_score_hashes(loaded: _LoadedCandidateArtifacts) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if loaded.node.score_path is not None:
        hashes[str(loaded.node.score_path)] = _hash_path(Path(loaded.node.score_path))
    for key, path in loaded.artifact_paths.items():
        if "score" in key and path not in hashes:
            hashes[path] = _hash_path(Path(path))
    if not hashes and loaded.score_raw is not None:
        hashes["score_payload"] = _stable_hash(loaded.score_raw)
    return hashes or {"missing_score": "missing_score"}


def _review_hash(review: ReviewRecord | None) -> str:
    if review is None:
        return "missing_review_record"
    return review.review_hash


def _candidate_record_hash(
    record: CandidateRecord | None,
    loaded: _LoadedCandidateArtifacts,
) -> str:
    if loaded.node.candidate_record_path is not None:
        return _hash_path(Path(loaded.node.candidate_record_path))
    if record is not None:
        return _stable_hash(record.model_dump(mode="json"))
    return "missing_candidate_record"


def _prompt_and_task_packet_ids(
    record: CandidateRecord | None,
    review: ReviewRecord | None,
) -> tuple[list[str], str]:
    task_packet_id = review.task_packet_id if review is not None else None
    prompt_ids: list[str] = []
    if record is not None:
        prompt_path = record.artifact_paths.get("prompt") or record.artifact_paths.get(
            "prompt_path"
        )
        if prompt_path:
            prompt_ids.append(Path(prompt_path).stem)
        task_packet_id = (
            task_packet_id
            or record.artifact_paths.get("task_packet_id")
            or record.artifact_paths.get("task_packet")
        )
    if task_packet_id and "/" in task_packet_id:
        task_packet_id = Path(task_packet_id).stem
    return sorted(dict.fromkeys(prompt_ids)), task_packet_id or "not_available"


def _idea_ids(record: CandidateRecord | None, node: RunnerNode) -> list[str]:
    ids = list(node.idea_ids)
    if record is not None:
        ids.extend(record.idea_ids)
        ids.extend(record.lineage.idea_ids)
    return sorted(dict.fromkeys(ids))


def _lineage(record: CandidateRecord | None, node: RunnerNode) -> dict[str, Any]:
    if record is not None:
        return record.lineage.model_dump(mode="json")
    return {
        "parent_ids": node.parent_ids,
        "mutation_kind": node.mutation_kind,
        "idea_ids": node.idea_ids,
        "selector_decision_id": node.selector_decision_id,
        "combination_plan_id": node.combination_plan_id,
        "ablation_arm_id": node.ablation_arm_id,
    }


def _code_config_hashes(
    record: CandidateRecord | None,
    review: ReviewRecord | None,
) -> dict[str, str]:
    if record is None:
        return {
            "candidate_code": review.candidate_code_hash if review is not None else "missing",
            "candidate_config": review.candidate_config_hash if review is not None else "missing",
            "resolved_config": "missing",
        }
    hashes = record.hashes.model_dump(mode="json")
    if review is not None:
        hashes.update(
            {
                "review_candidate_code": review.candidate_code_hash,
                "review_candidate_config": review.candidate_config_hash,
                "review_metadata": review.metadata_hash,
            }
        )
    return hashes


def _seed_redacted_summary(loaded: _LoadedCandidateArtifacts) -> dict[str, Any]:
    split_labels = sorted(
        {
            *([loaded.score.seed_split] if loaded.score is not None else []),
            *[node.seed_split for node in loaded.experiment_nodes if node.seed_split is not None],
        }
    )
    return {
        "promotion_seed_ids_visible": False,
        "hidden_stress_paths_visible": False,
        "seed_splits_observed": split_labels,
        "promotion_evidence_redacted": "promotion" in split_labels,
        "candidate_visible_summary": _text(loaded.node.prompt_summary or "not recorded"),
    }


def _failure_category(
    score: DiscoveryScore | None,
    node: RunnerNode,
) -> FailureCategory | None:
    value = score.failure_category if score is not None else node.failure_category
    if value in _FAILURE_CATEGORIES:
        return value  # type: ignore[return-value]
    return None


def _interesting_failure_tags(
    loaded: _LoadedCandidateArtifacts,
    report: AnalysisReport,
) -> list[str]:
    tags: list[str] = []
    category = _failure_category(loaded.score, loaded.node)
    if category in _INTERESTING_FAILURE_CATEGORIES:
        tags.append(str(category))
    if (
        report.baseline_comparison.get("better_than_baseline")
        and not report.credible_scientific_improvement
    ):
        tags.append("better_score_without_promotion_evidence")
    if report.scientific_diagnosis.get("category") == "better_score_missing_trivial_anchor":
        tags.append("missing_trivial_policy_anchor")
    if category in {"semantic_drift", "future_randomness_leakage", "hidden_seed_access"}:
        tags.append("semantic_or_seed_policy_violation")
    return sorted(dict.fromkeys(tags))


def _promotion_review_id(loaded: _LoadedCandidateArtifacts) -> str | None:
    for path in loaded.artifact_paths.values():
        if Path(path).name == "champion_review.json":
            return Path(path).stem
    return None


def _node_artifact_paths(node: RunnerNode, run_dir: Path) -> dict[str, str]:
    paths = {"candidate_store": str(run_dir / "candidate_store.json")}
    for key, value in {
        "score": node.score_path,
        "candidate_record": node.candidate_record_path,
        "run_dir": node.run_dir,
    }.items():
        if value is not None:
            paths[key] = str(value)
    return paths


def _load_review_record(score: DiscoveryScore | None) -> ReviewRecord | None:
    if score is None:
        return None
    path = score.artifacts.get("review_record")
    return _load_model(path, ReviewRecord)


def _load_gate_results(score: DiscoveryScore | None) -> list[EvaluationGateResult]:
    if score is None:
        return []
    results: list[EvaluationGateResult] = []
    seen: set[str] = set()
    for key, value in score.artifacts.items():
        if not key.startswith("evaluation_gate_result"):
            continue
        result = _load_model(value, EvaluationGateResult)
        if result is None or result.gate_result_id in seen:
            continue
        seen.add(result.gate_result_id)
        results.append(result)
    return results


def _load_model(path: str | Path | None, model_type: type[Any]) -> Any | None:
    raw = _load_json_dict(path)
    if raw is None:
        return None
    try:
        return model_type.model_validate(raw)
    except ValidationError:
        return None


def _load_json_dict(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.exists():
        return None
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else None


def _hidden_promotion_seed_ids(run_dir: Path) -> list[int]:
    summary = _load_json_dict(run_dir / "run_summary.json")
    if summary is None:
        return []
    config_path = summary.get("discovery_config")
    if not isinstance(config_path, str):
        return []
    try:
        discovery_config = load_discovery_config(Path(config_path))
        return load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    except Exception:
        return _hidden_promotion_seed_ids_from_yaml(Path(config_path))


def _hidden_promotion_seed_ids_from_yaml(config_path: Path) -> list[int]:
    if not config_path.exists():
        return []
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        return []
    seeds = raw.get("seeds")
    if not isinstance(seeds, Mapping):
        return []
    promotion_path = seeds.get("promotion")
    if not isinstance(promotion_path, str):
        return []
    promotion = Path(promotion_path)
    if not promotion.is_absolute() and not promotion.exists():
        promotion = config_path.parent / promotion
    if not promotion.exists():
        return []
    bundle = yaml.safe_load(promotion.read_text(encoding="utf-8"))
    if not isinstance(bundle, Mapping):
        return []
    seed_ids = bundle.get("seed_ids")
    if not isinstance(seed_ids, list):
        return []
    return [int(seed) for seed in seed_ids]


def _render_markdown_report(report: AnalysisReport) -> str:
    baseline = report.baseline_comparison
    primary = report.kpi_movement.get("primary_metric_value")
    failure_modes = report.failure_modes or ["none recorded"]
    recommendations = report.next_experiment_recommendations or ["none recorded"]
    agent_notes = report.agent_analysis_notes or {}
    agent_summary = agent_notes.get("prose_summary")
    mechanism_interpretation = agent_notes.get("mechanism_interpretation")
    risk_wording = agent_notes.get("risk_wording")
    lines = [
        f"# Analysis Report: {report.candidate_id}",
        "",
        "## Status",
        f"- Candidate status: {report.candidate_status}",
        f"- Credible scientific improvement: {report.credible_scientific_improvement}",
        f"- Guardrails: {report.guardrail_status}",
        "",
        "## Hypothesis",
        report.hypothesis,
        "",
        "## Implementation",
        report.implementation_summary,
        "",
        "## Baseline And KPIs",
        f"- Better than baseline: {baseline.get('better_than_baseline', False)}",
        f"- Best mean-total-cost delta: {baseline.get('best_delta_mean_total_cost')}",
        f"- Primary metric value: {primary}",
        "",
        "## MDP Effects",
        f"- Declared changes: {report.mdp_effects_declaration.get('declared_changes', [])}",
        "- Simulator semantics changed: False",
        "",
        "## Reproducibility",
        report.statistical_reproducibility_notes,
        "",
        "## Agent Notes",
        f"- Prose summary: {_text(agent_summary)}",
        f"- Mechanism interpretation: {_text(mechanism_interpretation)}",
        *[
            f"- Risk wording: {item}"
            for item in (risk_wording if isinstance(risk_wording, list) else [])
        ],
        "",
        "## Failure Modes",
        *[f"- {item}" for item in failure_modes],
        "",
        "## Next Experiments",
        *[f"- {item}" for item in recommendations],
        "",
        "## Artifact Citations",
        *[f"- {item}" for item in report.artifact_citations],
        "",
    ]
    return "\n".join(lines)


def _safe_path_id(value: str) -> str:
    safe = _SAFE_PATH_RE.sub("_", value.strip())
    return safe.strip("._") or "candidate"


def _text(value: Any) -> str:
    text = str(value) if value is not None else "not recorded"
    return text if text.strip() else "not recorded"


def _hash_path(path: Path) -> str:
    if not path.exists():
        return _stable_hash(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _redact_hidden_details(value: Any, hidden_seed_ids: Iterable[int]) -> Any:
    hidden = sorted(
        {int(seed) for seed in hidden_seed_ids},
        key=lambda seed: len(str(seed)),
        reverse=True,
    )
    if isinstance(value, Mapping):
        return {
            _redact_hidden_details(key, hidden): _redact_hidden_details(nested, hidden)
            for key, nested in value.items()
        }
    if isinstance(value, list):
        return [_redact_hidden_details(item, hidden) for item in value]
    if isinstance(value, tuple):
        return [_redact_hidden_details(item, hidden) for item in value]
    if isinstance(value, int) and not isinstance(value, bool):
        return _HIDDEN_SEED_TOKEN if value in hidden else value
    if isinstance(value, str):
        protected_seed_token = "\x00hidden_seed_token\x00"
        redacted = value.replace(_HIDDEN_SEED_TOKEN, protected_seed_token)
        for seed in hidden:
            redacted = redacted.replace(str(seed), protected_seed_token)
        for marker in _HIDDEN_PATH_MARKERS:
            redacted = redacted.replace(marker, _HIDDEN_PATH_TOKEN)
        return redacted.replace(protected_seed_token, _HIDDEN_SEED_TOKEN)
    return value


def _assert_no_hidden_detail_leaks(
    payload: Any,
    hidden_seed_ids: Iterable[int],
    *,
    artifact_name: str,
) -> None:
    leaked_seeds = find_seed_id_leaks(payload, hidden_seed_ids)
    if leaked_seeds:
        raise ValueError(f"{artifact_name} leaked hidden promotion seed IDs: {leaked_seeds}")
    rendered = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    rendered = rendered.replace(_HIDDEN_SEED_TOKEN, "")
    leaked_markers = [marker for marker in _HIDDEN_PATH_MARKERS if marker in rendered]
    if leaked_markers:
        raise ValueError(f"{artifact_name} leaked hidden path markers: {leaked_markers}")


__all__ = [
    "DiscoveryAnalysisCandidateResult",
    "DiscoveryAnalysisResult",
    "collect_nat_analysis_result",
    "run_discover_analyze",
]
