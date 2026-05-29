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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import yaml
from pydantic import ValidationError

from inventory_lab.config.discovery import DiscoveryContextBudgetConfig
from inventory_lab.discovery.agent_runtime import (
    AgentWorkflowExecutionResult,
    AgentWorkflowExecutorProtocol,
    resolve_agent_workflow_config_path,
)
from inventory_lab.discovery.analysis_evidence import (
    AnalysisEvidenceMemory,
    AnalysisEvidencePackBuildResult,
)
from inventory_lab.discovery.artifacts import DiscoveryArtifactStore, read_json_artifact
from inventory_lab.discovery.constants import (
    FINAL_FINDINGS_REPORT_JSON,
    FINAL_FINDINGS_REPORT_MD,
    FINAL_REPORT_DIR,
    ts2_pass_through_manifest_relative_path,
)
from inventory_lab.discovery.deep_agents_runner import DeepAgentsWorkflowExecutor
from inventory_lab.discovery.evaluator import load_discovery_config, load_seed_bundle
from inventory_lab.discovery.experiment_tree import ExperimentTreeNode, ExperimentTreeStore
from inventory_lab.discovery.models import (
    AnalysisReport,
    CandidateRecord,
    CandidateStatus,
    ContractDiagnostic,
    DiscoveryScore,
    EvaluationGateResult,
    FailureCategory,
    FinalFindingsReport,
    FinalReportArtifactRef,
    FinalReportBaselineComparison,
    FinalReportCandidateFinding,
    FinalReportPromotionPackageStatus,
    FinalReportRedactionAudit,
    ReviewRecord,
    SolutionDatabaseRecord,
    TS2PassThroughCandidateResult,
    TS2PassThroughManifest,
    contract_diagnostic,
)
from inventory_lab.discovery.nat_runner import NatWorkflowExecutor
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
_CREDENTIAL_TOKEN = "[REDACTED_CREDENTIAL]"
_SAFE_PATH_RE = re.compile(r"[^0-9A-Za-z._-]+")
_CREDENTIAL_PATTERNS = (
    re.compile(
        r"(?i)\b(api[_-]?key|token|secret|password|credential)\s*[:=]\s*"
        r"['\"]?([A-Za-z0-9_./+=:-]{8,})"
    ),
    re.compile(r"(?i)\bauthorization\s*[:=]\s*bearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)
_ENVIRONMENT_BLOCKER_MARKERS = (
    "cuda unavailable",
    "cuda not available",
    "gpu unavailable",
    "gpu visibility",
    "missing gpu",
    "inf_key missing",
    "missing credential",
    "credential missing",
    "deep agents runtime missing",
    "deep agents unavailable",
    "deepagents unavailable",
    "required model credential environment variable is unset",
    "nvidia inference api",
)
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
    agent_result: AgentWorkflowExecutionResult | None = None

    @property
    def nat_result(self) -> AgentWorkflowExecutionResult | None:
        """Legacy NAT result compatibility accessor."""
        return self.agent_result

    @property
    def analysis_report_paths(self) -> list[Path]:
        return [result.analysis_report_path for result in self.candidate_results]

    @property
    def markdown_report_paths(self) -> list[Path]:
        return [result.markdown_report_path for result in self.candidate_results]


@dataclass(frozen=True)
class FinalFindingsReportResult:
    """Returned by :func:`generate_final_findings_report`."""

    run_dir: Path
    output_dir: Path
    report_path: Path
    markdown_path: Path
    report: FinalFindingsReport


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


@dataclass(frozen=True)
class _FinalReportCandidateInputs:
    node: RunnerNode
    ts1_score: DiscoveryScore | None
    ts1_score_raw: dict[str, Any] | None
    candidate_record: CandidateRecord | None
    ts2_result: TS2PassThroughCandidateResult | None
    ts2_score: DiscoveryScore | None
    artifact_refs: list[FinalReportArtifactRef]
    blockers: list[str]


def run_discover_analyze(
    run_dir: Path,
    *,
    candidate_ids: Iterable[str] | None = None,
    all_evaluated: bool = False,
    human_notes: str | None = None,
    agent_workflow_config: Path | None = None,
    agent_executor: AgentWorkflowExecutorProtocol | None = None,
    nat_workflow_config: Path | None = None,
    nat_executor: AgentWorkflowExecutorProtocol | None = None,
) -> DiscoveryAnalysisResult:
    """Run mandatory agent analysis and load schema-valid output artifacts.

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
    executors_conflict = (
        agent_executor is not None
        and nat_executor is not None
        and agent_executor is not nat_executor
    )
    if executors_conflict:
        raise ValueError("agent_executor and nat_executor must refer to the same executor")
    legacy_nat_requested = (
        nat_executor is not None
        or nat_workflow_config is not None
        or _is_legacy_nat_workflow_config(agent_workflow_config)
    )
    executor = (
        agent_executor
        or nat_executor
        or (NatWorkflowExecutor() if legacy_nat_requested else DeepAgentsWorkflowExecutor())
    )
    workflow_config = resolve_agent_workflow_config_path(
        agent_workflow_config,
        nat_workflow_config,
    ) or Path(
        "configs/discovery/nat/analyze.yaml"
        if legacy_nat_requested
        else "configs/discovery/deep_agents/analyze.yaml"
    )
    trace_output_artifact_id = "nat_trace" if legacy_nat_requested else "agent_trace"
    output_artifact_ids = [
        "analysis/latest",
        "analysis_summary.json",
        "solution_database.jsonl",
        "solution_database_index.json",
        trace_output_artifact_id,
    ]
    agent_results: list[AgentWorkflowExecutionResult] = []
    for node in selected_nodes:
        agent_result = executor.run(
            workflow_config,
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
                "analysis_evidence_pack_artifact_id": (analysis_evidence.evidence_pack_artifact_id),
                "analysis_evidence_pack_id": analysis_evidence.evidence_pack.evidence_pack_id,
                "analysis_evidence_pack_hash": analysis_evidence.evidence_pack.evidence_pack_hash,
                "analysis_evidence_pack_budget_report": analysis_evidence.budget_report,
            },
        )
        _validate_agent_analysis_evidence_citations(agent_result, analysis_evidence)
        agent_results.append(agent_result)
    agent_result = _merge_agent_analysis_results(agent_results)
    return collect_agent_analysis_result(
        run_dir,
        selected_nodes=selected_nodes,
        agent_result=agent_result,
        analysis_evidence=analysis_evidence,
    )


def generate_final_findings_report(
    discovery_config_path: Path,
    run_dir: Path,
    *,
    output: Path | None = None,
) -> FinalFindingsReportResult:
    """Generate the durable final 10-NN study report from persisted artifacts.

    The report is a reader over existing discovery artifacts. It does not run
    evaluators, select candidates, invoke agent workflows, or change simulator semantics.
    Missing evidence is represented as a typed blocked classification.
    """
    run_dir = Path(run_dir)
    output_dir = Path(output) if output is not None else run_dir / FINAL_REPORT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).isoformat()
    blockers: list[dict[str, Any]] = []
    source_refs: list[FinalReportArtifactRef] = []

    discovery_config = None
    try:
        discovery_config = load_discovery_config(discovery_config_path)
    except Exception as exc:
        blockers.append(
            _report_blocker(
                "artifact_contract",
                "invalid_discovery_config",
                f"{type(exc).__name__}: {exc}",
                str(discovery_config_path),
            )
        )

    hidden_seed_ids = (
        load_seed_bundle(discovery_config.seeds.promotion).seed_ids
        if discovery_config is not None
        else _hidden_promotion_seed_ids(run_dir)
    )

    for ref in _base_source_refs(run_dir):
        source_refs.append(ref)
    candidate_store_path = run_dir / "candidate_store.json"
    nodes = _load_runner_nodes_for_report(candidate_store_path, blockers=blockers)
    if not candidate_store_path.exists():
        source_refs.append(_artifact_ref(run_dir, "candidate_store.json", kind="candidate_store"))

    nn_progress: dict[str, Any] | None = None
    if discovery_config is not None and nodes:
        try:
            from inventory_lab.discovery.runner import build_nn_study_progress

            nn_progress = build_nn_study_progress(
                discovery_config,
                nodes,
                run_dir=run_dir,
            ).model_dump(mode="json")
        except Exception as exc:
            blockers.append(
                _report_blocker(
                    "artifact_contract",
                    "invalid_nn_study_progress",
                    f"{type(exc).__name__}: {exc}",
                    "candidate_store.json",
                )
            )

    ts2_manifest = _load_ts2_manifest_for_report(run_dir, blockers=blockers)
    if ts2_manifest is not None:
        source_refs.extend(_ts2_manifest_source_refs(run_dir, ts2_manifest))
    elif any(_node_has_ts1_passed_score(run_dir, node) for node in nodes):
        blockers.append(
            _report_blocker(
                "artifact_contract",
                "missing_ts2_pass_through_manifest",
                "TS1-passing candidates require TS2 pass-through result or exclusion evidence.",
                ts2_pass_through_manifest_relative_path(),
            )
        )

    candidate_inputs = [
        _load_final_report_candidate_inputs(
            run_dir,
            node,
            ts2_result=_ts2_result_for_node(ts2_manifest, node.node_id),
        )
        for node in nodes
    ]
    candidates = [_candidate_final_finding(run_dir, item) for item in candidate_inputs]
    for item in candidate_inputs:
        for blocker in item.blockers:
            blockers.append(
                _report_blocker("artifact_contract", blocker, blocker, "candidate_store.json")
            )
    for candidate in candidates:
        source_refs.extend(candidate.artifact_refs)

    source_refs.extend(_analysis_and_solution_refs(run_dir))
    promotion_package = _final_report_promotion_status(
        run_dir,
        candidates=candidates,
    )
    source_refs.extend(promotion_package.artifact_refs)
    source_refs = _dedupe_report_refs(source_refs)
    source_ref_diagnostics = _source_ref_diagnostics(source_refs)

    redaction_audit = _build_final_report_redaction_audit(
        run_dir,
        hidden_seed_ids=hidden_seed_ids,
        source_refs=source_refs,
    )
    if redaction_audit.status == "failed":
        blockers.append(
            _report_blocker(
                "artifact_contract",
                "redaction_audit_failed",
                (
                    "One or more source artifacts contained hidden seed, hidden stress, "
                    "or credential material."
                ),
                f"{FINAL_REPORT_DIR}/{FINAL_FINDINGS_REPORT_JSON}",
            )
        )

    classification = _final_report_classification(
        candidates=candidates,
        ts2_manifest=ts2_manifest,
        blockers=blockers,
        redaction_audit=redaction_audit,
    )
    summary = _final_report_summary(
        nodes=nodes,
        candidates=candidates,
        ts2_manifest=ts2_manifest,
        nn_progress=nn_progress,
        blockers=blockers,
    )
    study_contract = _final_report_study_contract(
        discovery_config_path,
        discovery_config=discovery_config,
        nn_progress=nn_progress,
        ts2_manifest=ts2_manifest,
    )
    diagnostics = _final_report_diagnostics(
        blockers=blockers,
        candidates=candidates,
        promotion_package=promotion_package,
        source_ref_diagnostics=source_ref_diagnostics,
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "final_findings_report",
        "report_id": f"final_findings_{_stable_hash(str(run_dir))[:12]}",
        "report_hash": "0" * 64,
        "created_at": created_at,
        "run_dir": str(run_dir),
        "discovery_config_path": str(discovery_config_path),
        "classification": classification,
        "summary": summary,
        "study_contract": study_contract,
        "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
        "promotion_package": promotion_package.model_dump(mode="json"),
        "redaction_audit": redaction_audit.model_dump(mode="json"),
        "blockers": blockers,
        "diagnostics": [diagnostic.model_dump(mode="json") for diagnostic in diagnostics],
        "source_artifact_refs": [ref.model_dump(mode="json") for ref in source_refs],
    }
    payload = _redact_final_report_payload(payload, hidden_seed_ids)
    payload["report_hash"] = _stable_hash(
        {key: value for key, value in payload.items() if key != "report_hash"}
    )
    report = FinalFindingsReport.model_validate(payload)
    report_json = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True)
    _assert_no_hidden_detail_leaks(report_json, hidden_seed_ids, artifact_name="final_report")
    _assert_no_credential_leaks(report_json, artifact_name="final_report")
    report_path = output_dir / FINAL_FINDINGS_REPORT_JSON
    report_path.write_text(report_json + "\n", encoding="utf-8")

    markdown = _render_final_findings_markdown(report)
    _assert_no_hidden_detail_leaks(markdown, hidden_seed_ids, artifact_name="final_report.md")
    _assert_no_credential_leaks(markdown, artifact_name="final_report.md")
    markdown_path = output_dir / FINAL_FINDINGS_REPORT_MD
    markdown_path.write_text(markdown, encoding="utf-8")

    return FinalFindingsReportResult(
        run_dir=run_dir,
        output_dir=output_dir,
        report_path=report_path,
        markdown_path=markdown_path,
        report=report,
    )


def _load_runner_nodes_for_report(
    candidate_store_path: Path,
    *,
    blockers: list[dict[str, Any]],
) -> list[RunnerNode]:
    if not candidate_store_path.exists():
        blockers.append(
            _report_blocker(
                "artifact_contract",
                "missing_candidate_store",
                "candidate_store.json is required to regenerate the final findings report.",
                "candidate_store.json",
            )
        )
        return []
    try:
        raw = json.loads(candidate_store_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        blockers.append(
            _report_blocker(
                "artifact_contract",
                "malformed_candidate_store",
                f"{type(exc).__name__}: {exc}",
                "candidate_store.json",
            )
        )
        return []
    if not isinstance(raw, list):
        blockers.append(
            _report_blocker(
                "artifact_contract",
                "malformed_candidate_store",
                "candidate_store.json must contain a JSON list.",
                "candidate_store.json",
            )
        )
        return []
    nodes: list[RunnerNode] = []
    for index, item in enumerate(raw):
        try:
            nodes.append(RunnerNode.model_validate(item))
        except ValidationError as exc:
            blockers.append(
                _report_blocker(
                    "artifact_contract",
                    "invalid_candidate_store_node",
                    f"candidate_store.json entry {index} failed schema validation: {exc}",
                    "candidate_store.json",
                )
            )
    return sorted(nodes, key=lambda node: node.sequence)


def _load_ts2_manifest_for_report(
    run_dir: Path,
    *,
    blockers: list[dict[str, Any]],
) -> TS2PassThroughManifest | None:
    candidates: list[Path] = []
    summary = _load_json_dict(run_dir / "run_summary.json")
    if isinstance(summary, Mapping):
        ts2 = summary.get("ts2_pass_through")
        if isinstance(ts2, Mapping) and isinstance(ts2.get("manifest_path"), str):
            candidates.append(_resolve_report_path(run_dir, ts2["manifest_path"]))
    candidates.append(run_dir / ts2_pass_through_manifest_relative_path())
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if not candidate.exists():
            continue
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            return TS2PassThroughManifest.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            blockers.append(
                _report_blocker(
                    "artifact_contract",
                    "malformed_ts2_pass_through_manifest",
                    f"{type(exc).__name__}: {exc}",
                    _run_relative_path(run_dir, candidate),
                )
            )
            return None
    return None


def _load_final_report_candidate_inputs(
    run_dir: Path,
    node: RunnerNode,
    *,
    ts2_result: TS2PassThroughCandidateResult | None,
) -> _FinalReportCandidateInputs:
    blockers: list[str] = []
    refs = [_artifact_ref(run_dir, "candidate_store.json", kind="candidate_store")]
    ts1_score_path = _resolve_report_path(run_dir, node.score_path)
    ts1_score_raw = _load_json_dict_for_report(ts1_score_path, blockers, "ts1_score")
    ts1_score = _load_model_for_report(ts1_score_path, DiscoveryScore, blockers, "ts1_score")
    if node.evaluated and ts1_score is None:
        blockers.append("missing_or_invalid_ts1_score")
    if node.score_path is not None:
        refs.append(_artifact_ref(run_dir, node.score_path, kind="ts1_score"))
    candidate_record_path = _resolve_report_path(run_dir, node.candidate_record_path)
    candidate_record = _load_model_for_report(
        candidate_record_path,
        CandidateRecord,
        blockers,
        "candidate_record",
    )
    if node.evaluated and candidate_record is None:
        blockers.append("missing_or_invalid_candidate_record")
    if node.candidate_record_path is not None:
        refs.append(_artifact_ref(run_dir, node.candidate_record_path, kind="candidate_record"))
    if node.run_dir is not None:
        refs.append(_artifact_ref(run_dir, node.run_dir, kind="evaluation_run_dir"))
    if ts1_score is not None:
        refs.extend(_score_artifact_refs(run_dir, ts1_score, prefix="ts1"))
        blockers.extend(_score_baseline_contract_blockers(ts1_score, prefix="ts1"))
    if candidate_record is not None:
        refs.extend(_candidate_record_artifact_refs(run_dir, candidate_record))

    ts2_score = None
    if ts2_result is not None:
        refs.extend(_ts2_result_artifact_refs(run_dir, ts2_result))
        ts2_score = _load_model_for_report(
            _resolve_report_path(run_dir, ts2_result.ts2_score_path),
            DiscoveryScore,
            blockers,
            "ts2_score",
        )
        if ts2_result.status in {"passed", "failed"} and ts2_score is None:
            blockers.append("missing_or_invalid_ts2_score")
        if ts2_score is not None:
            blockers.extend(_score_baseline_contract_blockers(ts2_score, prefix="ts2"))
    return _FinalReportCandidateInputs(
        node=node,
        ts1_score=ts1_score,
        ts1_score_raw=ts1_score_raw,
        candidate_record=candidate_record,
        ts2_result=ts2_result,
        ts2_score=ts2_score,
        artifact_refs=_dedupe_report_refs(refs),
        blockers=sorted(dict.fromkeys(blockers)),
    )


def _candidate_final_finding(
    run_dir: Path,
    inputs: _FinalReportCandidateInputs,
) -> FinalReportCandidateFinding:
    node = inputs.node
    record = inputs.candidate_record
    ts1_score = inputs.ts1_score
    ts2_score = inputs.ts2_score
    comparisons = [
        *_final_report_comparisons(run_dir, ts1_score, source_kind="ts1_score"),
        *_final_report_comparisons(run_dir, ts2_score, source_kind="ts2_score"),
    ]
    metrics: dict[str, Any] = {}
    if ts1_score is not None:
        metrics["ts1"] = {
            "status": ts1_score.status,
            "primary_metric": ts1_score.primary_metric,
            "values": ts1_score.metrics,
        }
    if ts2_score is not None:
        metrics["ts2"] = {
            "status": ts2_score.status,
            "primary_metric": ts2_score.primary_metric,
            "values": ts2_score.metrics,
        }
    failure_categories = [
        value
        for value in (
            node.failure_category,
            ts1_score.failure_category if ts1_score is not None else None,
            ts2_score.failure_category if ts2_score is not None else None,
            (
                str(inputs.ts2_result.exclusion_reason)
                if inputs.ts2_result is not None and inputs.ts2_result.exclusion_reason
                else None
            ),
        )
        if value
    ]
    lineage = (
        record.lineage.model_dump(mode="json")
        if record is not None
        else {
            "parent_ids": node.parent_ids,
            "mutation_kind": node.mutation_kind,
            "idea_ids": node.idea_ids,
            "selector_decision_id": node.selector_decision_id,
            "combination_plan_id": node.combination_plan_id,
            "ablation_arm_id": node.ablation_arm_id,
        }
    )
    return FinalReportCandidateFinding(
        node_id=node.node_id,
        candidate_id=(
            ts1_score.candidate_id
            if ts1_score is not None
            else record.candidate_id
            if record is not None
            else node.evaluator_candidate_id
        ),
        source_kind=node.source_kind,
        family=record.family if record is not None else node.family,
        representation=record.representation if record is not None else node.representation,
        policy_search_representation=(
            record.policy_search_representation
            if record is not None
            else node.policy_search_representation
        ),
        action_format=record.action_format if record is not None else node.action_format,
        implementation_mechanism=(
            record.implementation_mechanism if record is not None else node.implementation_mechanism
        ),
        lineage=lineage,
        training_status=_final_report_training_status(record),
        ts1_status=_score_status_payload(run_dir, node.score_path, ts1_score),
        ts2_status=_ts2_status_payload(run_dir, inputs.ts2_result, ts2_score),
        metrics=metrics,
        baseline_comparisons=comparisons,
        beat_configured_ss=any(
            comparison.comparison_kind == "configured_ss" and comparison.better_than_baseline
            for comparison in comparisons
        ),
        beat_trivial_policy=any(
            comparison.comparison_kind == "trivial_policy" and comparison.better_than_baseline
            for comparison in comparisons
        ),
        kpi_movement=_final_report_kpi_movement(ts1_score, ts2_score),
        runtime_memory=_final_report_runtime_memory(node, ts1_score, ts2_score, inputs.ts2_result),
        hardware=_final_report_hardware(ts1_score, ts2_score),
        failure_categories=sorted(dict.fromkeys(str(item) for item in failure_categories)),
        blockers=inputs.blockers,
        diagnostics=_candidate_finding_diagnostics(
            run_dir,
            inputs,
            baseline_comparisons=comparisons,
        ),
        artifact_refs=_dedupe_report_refs(inputs.artifact_refs),
    )


def _final_report_comparisons(
    run_dir: Path,
    score: DiscoveryScore | None,
    *,
    source_kind: str,
) -> list[FinalReportBaselineComparison]:
    if score is None:
        return []
    score_path = score.artifacts.get("score")
    if score_path is None:
        score_path = "score_payload"
    ref = _artifact_ref(run_dir, score_path, kind=source_kind)
    source_hashes = {ref.path: ref.hash} if ref.hash is not None else {}
    comparisons: list[FinalReportBaselineComparison] = []
    for comparison in score.baseline_comparisons:
        comparisons.append(
            FinalReportBaselineComparison(
                baseline_id=comparison.baseline_id,
                comparison_kind=(
                    "trivial_policy"
                    if _is_trivial_baseline_id(comparison.baseline_id)
                    else "configured_ss"
                ),
                delta_mean_total_cost=comparison.delta_mean_total_cost,
                percent_delta_mean_total_cost=comparison.percent_delta_mean_total_cost,
                common_random_numbers=comparison.common_random_numbers,
                better_than_baseline=comparison.delta_mean_total_cost < 0.0,
                reason=comparison.reason,
                source_artifact_paths=[ref.path],
                source_hashes=source_hashes,
            )
        )
    return comparisons


def _score_baseline_contract_blockers(score: DiscoveryScore, *, prefix: str) -> list[str]:
    baseline_ids = [comparison.baseline_id for comparison in score.baseline_comparisons]
    blockers: list[str] = []
    if not any(not _is_trivial_baseline_id(baseline_id) for baseline_id in baseline_ids):
        blockers.append(f"missing_{prefix}_configured_baseline_comparison")
    if not any(_is_trivial_baseline_id(baseline_id) for baseline_id in baseline_ids):
        blockers.append(f"missing_{prefix}_trivial_baseline_comparison")
    return blockers


def _candidate_finding_diagnostics(
    run_dir: Path,
    inputs: _FinalReportCandidateInputs,
    *,
    baseline_comparisons: Sequence[FinalReportBaselineComparison],
) -> list[ContractDiagnostic]:
    diagnostics: list[ContractDiagnostic] = []
    for blocker in inputs.blockers:
        diagnostics.append(
            _final_report_candidate_diagnostic(
                run_dir,
                inputs,
                category=blocker,
            )
        )
    if inputs.ts2_result is not None:
        diagnostics.extend(inputs.ts2_result.diagnostics)
    if inputs.ts1_score is not None and baseline_comparisons:
        diagnostics.extend(_baseline_comparison_hash_diagnostics(baseline_comparisons))
    return _dedupe_contract_diagnostics(diagnostics)


def _final_report_candidate_diagnostic(
    run_dir: Path,
    inputs: _FinalReportCandidateInputs,
    *,
    category: str,
) -> ContractDiagnostic:
    return contract_diagnostic(
        code=f"FINAL_REPORT_{category.upper()}",
        severity="error",
        classification_impact="blocked_artifact_contract",
        missing_or_invalid_field=_final_report_candidate_field(category),
        producer=_final_report_candidate_producer(category),
        consumer="inventory-lab discover-final-report",
        owner="Final report candidate input contract",
        owning_contract="src/inventory_lab/discovery/analysis.py generate_final_findings_report",
        path_or_command=_final_report_candidate_path(run_dir, inputs, category),
        redacted_remediation_hint=_final_report_candidate_hint(category),
    )


def _final_report_candidate_field(category: str) -> str:
    if "ts1_score" in category:
        return "candidate_store[].score_path"
    if "candidate_record" in category:
        return "candidate_store[].candidate_record_path"
    if "ts2_score" in category:
        return "TS2PassThroughCandidateResult.ts2_score_path"
    if "configured_baseline_comparison" in category or "trivial_baseline_comparison" in category:
        return "DiscoveryScore.baseline_comparisons"
    return "final_report.candidates[].blockers"


def _final_report_candidate_producer(category: str) -> str:
    if "ts2" in category:
        return "discover-ts2-pass-through"
    if "candidate_record" in category:
        return "discover-evaluate candidate record artifact"
    return "discover-evaluate score artifact"


def _final_report_candidate_path(
    run_dir: Path,
    inputs: _FinalReportCandidateInputs,
    category: str,
) -> str:
    if "ts2_score" in category and inputs.ts2_result is not None:
        return str(inputs.ts2_result.ts2_score_path or "ts2_stress")
    if "candidate_record" in category and inputs.node.candidate_record_path:
        return str(inputs.node.candidate_record_path)
    if inputs.node.score_path:
        return str(inputs.node.score_path)
    return _run_relative_path(run_dir, run_dir / "candidate_store.json")


def _final_report_candidate_hint(category: str) -> str:
    if "configured_baseline_comparison" in category:
        return "Regenerate score evidence with the configured (s,S) baseline comparison."
    if "trivial_baseline_comparison" in category:
        return "Regenerate score evidence with a trivial-policy baseline comparison."
    if "ts2_score" in category:
        return "Restore the TS2 score cited by the pass-through result."
    if "candidate_record" in category:
        return "Restore a valid CandidateRecord artifact for the evaluated candidate."
    if "ts1_score" in category:
        return "Restore a valid TS1 DiscoveryScore artifact for the evaluated candidate."
    return "Repair the candidate input artifact before regenerating the final report."


def _baseline_comparison_hash_diagnostics(
    comparisons: Sequence[FinalReportBaselineComparison],
) -> list[ContractDiagnostic]:
    diagnostics: list[ContractDiagnostic] = []
    for comparison in comparisons:
        for path in comparison.source_artifact_paths:
            if path not in comparison.source_hashes:
                diagnostics.append(
                    contract_diagnostic(
                        code="FINAL_REPORT_BASELINE_COMPARISON_HASH_MISSING",
                        severity="error",
                        classification_impact="blocked_artifact_contract",
                        missing_or_invalid_field="baseline_comparison.source_hashes",
                        producer="discover-evaluate score artifact",
                        consumer="inventory-lab discover-final-report",
                        owner="Final report baseline comparison contract",
                        owning_contract=(
                            "src/inventory_lab/discovery/models.py FinalReportBaselineComparison"
                        ),
                        path_or_command=path,
                        redacted_remediation_hint=(
                            "Regenerate the final report from hash-addressed source artifacts."
                        ),
                    )
                )
    return diagnostics


def _final_report_training_status(record: CandidateRecord | None) -> dict[str, Any]:
    if record is None:
        return {"status": "missing_candidate_record"}
    attempted = bool(
        record.training_config_snapshot
        or record.training_config_hash
        or record.training_evidence_tier
        or record.checkpoint_path
        or record.checkpoint_hash
    )
    complete = bool(
        record.training_config_snapshot
        and record.training_config_hash
        and record.training_evidence_tier
        and record.checkpoint_path
        and record.checkpoint_hash
        and record.training_ranking_eligible is True
    )
    return {
        "attempted": attempted,
        "complete": complete,
        "evidence_tier": record.training_evidence_tier,
        "ranking_eligible": record.training_ranking_eligible,
        "training_config_snapshot": record.training_config_snapshot,
        "training_config_hash": record.training_config_hash,
        "checkpoint_path": record.checkpoint_path,
        "checkpoint_hash": record.checkpoint_hash,
        "implementation_mechanism": record.implementation_mechanism,
    }


def _score_status_payload(
    run_dir: Path,
    score_path: str | None,
    score: DiscoveryScore | None,
) -> dict[str, Any]:
    if score is None:
        return {"status": "missing", "score_path": _relative_path_or_none(run_dir, score_path)}
    return {
        "status": score.status,
        "score_path": _relative_path_or_none(run_dir, score_path),
        "seed_split": score.seed_split,
        "scenario": score.scenario,
        "primary_metric": score.primary_metric,
        "primary_metric_value": score.metrics.get(score.primary_metric),
        "failure_category": score.failure_category,
        "failure_reason": score.failure_reason,
    }


def _ts2_status_payload(
    run_dir: Path,
    result: TS2PassThroughCandidateResult | None,
    score: DiscoveryScore | None,
) -> dict[str, Any]:
    if result is None:
        return {"status": "not_attempted", "reason": "no_ts2_pass_through_result"}
    payload: dict[str, Any] = {
        "status": result.status,
        "gate_name": result.gate_name,
        "gate_kind": result.gate_kind,
        "gate_target": result.gate_target,
        "gate_action_shape": result.gate_action_shape,
        "ts2_score_path": result.ts2_score_path,
        "ts2_gate_artifact_path": result.ts2_gate_artifact_path,
        "exclusion_reason": result.exclusion_reason,
        "exclusion_message": result.exclusion_message,
    }
    if score is not None:
        payload["primary_metric_value"] = score.metrics.get(score.primary_metric)
        payload["failure_category"] = score.failure_category
        payload["failure_reason"] = score.failure_reason
    return _redact_hidden_details(payload, _hidden_promotion_seed_ids(run_dir))


def _final_report_kpi_movement(
    ts1_score: DiscoveryScore | None,
    ts2_score: DiscoveryScore | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if ts1_score is not None:
        payload["ts1"] = _kpi_movement(ts1_score)
    if ts2_score is not None:
        payload["ts2"] = _kpi_movement(ts2_score)
    return payload or {"status": "missing_scores"}


def _final_report_runtime_memory(
    node: RunnerNode,
    ts1_score: DiscoveryScore | None,
    ts2_score: DiscoveryScore | None,
    ts2_result: TS2PassThroughCandidateResult | None,
) -> dict[str, Any]:
    return {
        "runner_runtime_sec": node.runtime_sec,
        "runner_peak_memory_bytes": node.peak_memory_bytes,
        "ts1_runtime_sec": ts1_score.runtime_sec if ts1_score is not None else None,
        "ts1_peak_memory_bytes": ts1_score.peak_memory_bytes if ts1_score is not None else None,
        "ts2_runtime_sec": (
            ts2_result.runtime_sec
            if ts2_result is not None
            else ts2_score.runtime_sec
            if ts2_score is not None
            else None
        ),
        "ts2_peak_memory_bytes": (
            ts2_result.peak_memory_bytes
            if ts2_result is not None
            else ts2_score.peak_memory_bytes
            if ts2_score is not None
            else None
        ),
    }


def _final_report_hardware(
    ts1_score: DiscoveryScore | None,
    ts2_score: DiscoveryScore | None,
) -> dict[str, Any]:
    return {
        "ts1": ts1_score.hardware if ts1_score is not None else {},
        "ts2": ts2_score.hardware if ts2_score is not None else {},
    }


def _final_report_classification(
    *,
    candidates: list[FinalReportCandidateFinding],
    ts2_manifest: TS2PassThroughManifest | None,
    blockers: list[dict[str, Any]],
    redaction_audit: FinalReportRedactionAudit,
) -> str:
    if any(blocker.get("kind") == "environment" for blocker in blockers):
        return "blocked_environment"
    if redaction_audit.status == "failed":
        return "blocked_artifact_contract"
    artifact_blockers = [
        blocker for blocker in blockers if blocker.get("kind") == "artifact_contract"
    ]
    if artifact_blockers:
        return "blocked_artifact_contract"
    ts1_passers = [
        candidate
        for candidate in candidates
        if candidate.ts1_status.get("status") == "passed"
        and candidate.ts1_status.get("scenario") == "test_structure_1"
    ]
    if not ts1_passers:
        return "completed_no_ts1_passers"
    if ts2_manifest is not None and ts2_manifest.resolver.selected_count > 0:
        passed_ts2 = [
            result for result in ts2_manifest.candidate_results if result.status == "passed"
        ]
        if not passed_ts2:
            return "completed_no_ts2_passers"
    elif ts2_manifest is not None and ts2_manifest.resolver.selected_count == 0:
        return "completed_no_ts2_passers"
    if any(candidate.beat_configured_ss for candidate in candidates):
        return "winner_found"
    return "completed_no_winner"


def _final_report_summary(
    *,
    nodes: list[RunnerNode],
    candidates: list[FinalReportCandidateFinding],
    ts2_manifest: TS2PassThroughManifest | None,
    nn_progress: dict[str, Any] | None,
    blockers: list[dict[str, Any]],
) -> dict[str, Any]:
    evaluated = [node for node in nodes if node.evaluated]
    return {
        "candidate_store_count": len(nodes),
        "evaluated_count": len(evaluated),
        "passed_count": sum(1 for node in evaluated if node.status == "passed"),
        "failed_count": sum(1 for node in evaluated if node.status == "failed"),
        "target_nn_candidates": (
            nn_progress.get("target_nn_candidates") if nn_progress is not None else 10
        ),
        "completed_nn_candidates": (
            nn_progress.get("completed_count") if nn_progress is not None else None
        ),
        "target_nn_candidates_satisfied": (
            nn_progress.get("target_satisfied") if nn_progress is not None else None
        ),
        "ts1_passing_candidates": [
            candidate.node_id
            for candidate in candidates
            if candidate.ts1_status.get("status") == "passed"
            and candidate.ts1_status.get("scenario") == "test_structure_1"
        ],
        "ts2_counts": ts2_manifest.counts if ts2_manifest is not None else None,
        "winner_candidate_ids": [
            candidate.node_id for candidate in candidates if candidate.beat_configured_ss
        ],
        "blocker_count": len(blockers),
    }


def _final_report_study_contract(
    discovery_config_path: Path,
    *,
    discovery_config: Any | None,
    nn_progress: dict[str, Any] | None,
    ts2_manifest: TS2PassThroughManifest | None,
) -> dict[str, Any]:
    config_hash = _hash_path(discovery_config_path)
    return {
        "target_nn_candidates": 10,
        "target_nn_candidates_evidence": nn_progress or {},
        "ts1_first_ranking_target": True,
        "ts2_pass_through_required_for_ts1_passers": True,
        "ts2_pass_through_manifest": (
            ts2_manifest.artifact_paths.get("manifest") if ts2_manifest is not None else None
        ),
        "baseline_outperformance_reported_not_required": True,
        "simulator_semantics_changed": False,
        "discovery_config_path": str(discovery_config_path),
        "discovery_config_hash": config_hash,
        "target": (
            {
                "scenario": discovery_config.target.scenario,
                "experiment": str(discovery_config.target.experiment),
                "primary_metric": discovery_config.target.primary_metric,
                "candidate_action_shape": discovery_config.candidate.action_shape,
            }
            if discovery_config is not None
            else {}
        ),
    }


def _final_report_promotion_status(
    run_dir: Path,
    *,
    candidates: list[FinalReportCandidateFinding],
) -> FinalReportPromotionPackageStatus:
    review_paths = sorted(run_dir.glob("*/champion_review.json"))
    if not review_paths:
        if any(candidate.beat_configured_ss for candidate in candidates):
            return FinalReportPromotionPackageStatus(
                status="not_attempted",
                reason=(
                    "At least one candidate beat the configured baseline, but no "
                    "champion_review.json package was found."
                ),
            )
        return FinalReportPromotionPackageStatus(
            status="not_applicable",
            reason=(
                "No candidate had configured-baseline outperformance requiring promotion packaging."
            ),
        )
    from inventory_lab.discovery.promotion import load_champion_promotion_artifact

    blocked: list[FinalReportPromotionPackageStatus] = []
    for review_path in review_paths:
        refs = [_artifact_ref(run_dir, review_path, kind="champion_review")]
        pr_path = review_path.with_name("champion_pr.md")
        if pr_path.exists():
            refs.append(_artifact_ref(run_dir, pr_path, kind="champion_pr"))
        try:
            artifact = load_champion_promotion_artifact(review_path)
        except Exception as exc:
            blocked.append(
                FinalReportPromotionPackageStatus(
                    status="blocked",
                    reason=f"promotion package could not be loaded: {type(exc).__name__}",
                    artifact_refs=_dedupe_report_refs(refs),
                    blocker_categories=["malformed_promotion_package"],
                )
            )
            continue
        if artifact.status == "needs_human_review":
            return FinalReportPromotionPackageStatus(
                status="ready",
                reason="Promotion package is ready for explicit human review.",
                candidate_node_id=artifact.candidate_node_id,
                artifact_refs=_dedupe_report_refs(refs),
                blocker_categories=[],
            )
        blocked.append(
            FinalReportPromotionPackageStatus(
                status="blocked",
                reason=(
                    "Promotion package was generated but deterministic promotion "
                    "criteria are blocked."
                ),
                candidate_node_id=artifact.candidate_node_id,
                artifact_refs=_dedupe_report_refs(refs),
                blocker_categories=[finding.category for finding in artifact.blocker_findings],
            )
        )
    if blocked:
        return blocked[0]
    return FinalReportPromotionPackageStatus(
        status="not_attempted",
        reason="No valid promotion package artifacts were found.",
    )


def _base_source_refs(run_dir: Path) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for kind, relative in (
        ("candidate_store", "candidate_store.json"),
        ("run_summary", "run_summary.json"),
        ("throughput_summary", "throughput_summary.json"),
        ("manifest", "manifest.json"),
        ("gate_catalog", "discovery_gate_catalog.json"),
        ("search_controller", "search_controller.json"),
        ("experiment_tree", "experiment_tree.json"),
        ("automated_review", "automated_review.json"),
    ):
        path = run_dir / relative
        if path.exists():
            refs.append(_artifact_ref(run_dir, relative, kind=kind))
    refs.extend(_agent_trace_source_refs(run_dir))
    return refs


def _agent_trace_source_refs(run_dir: Path) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for path in sorted((run_dir / "deep_agents" / "traces").glob("*.jsonl")):
        refs.append(_artifact_ref(run_dir, path, kind="agent_trace"))
    return refs


def _analysis_and_solution_refs(run_dir: Path) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for kind, relative in (
        ("analysis_summary", "analysis_summary.json"),
        ("analysis_evidence_pack", "analysis_evidence/analysis_evidence_pack.json"),
        ("solution_database", "solution_database.jsonl"),
        ("solution_database_index", "solution_database_index.json"),
    ):
        if (run_dir / relative).exists():
            refs.append(_artifact_ref(run_dir, relative, kind=kind))
    for path in sorted((run_dir / "analysis").glob("*/analysis_report.json")):
        refs.append(_artifact_ref(run_dir, path, kind="analysis_report"))
    return refs


def _score_artifact_refs(
    run_dir: Path,
    score: DiscoveryScore,
    *,
    prefix: str,
) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for key, value in sorted(score.artifacts.items()):
        if isinstance(value, str) and value.strip():
            refs.append(_artifact_ref(run_dir, value, kind=f"{prefix}_{key}"))
    return refs


def _candidate_record_artifact_refs(
    run_dir: Path,
    record: CandidateRecord,
) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for key, value in sorted(record.artifact_paths.items()):
        if isinstance(value, str) and value.strip():
            refs.append(_artifact_ref(run_dir, value, kind=f"candidate_{key}"))
    for kind, value in (
        ("training_config_snapshot", record.training_config_snapshot),
        ("checkpoint", record.checkpoint_path),
    ):
        if value:
            refs.append(_artifact_ref(run_dir, value, kind=kind))
    provenance = record.implementation_provenance
    if provenance is not None:
        for kind, value in (
            ("candidate_harness_manifest", provenance.candidate_harness_manifest_path),
            ("candidate_harness_run_record", provenance.candidate_harness_run_record_path),
            (
                "candidate_workspace_output_summary",
                provenance.candidate_workspace_output_summary_path,
            ),
            ("candidate_harness_review_record", provenance.review_record_path),
        ):
            if value:
                refs.append(_artifact_ref(run_dir, value, kind=kind))
    return refs


def _ts2_manifest_source_refs(
    run_dir: Path,
    manifest: TS2PassThroughManifest,
) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for kind, value in (
        ("ts2_pass_through_manifest", manifest.artifact_paths.get("manifest")),
        ("ts2_pass_through_resolution", manifest.artifact_paths.get("resolution")),
    ):
        if isinstance(value, str) and value.strip():
            refs.append(_artifact_ref(run_dir, value, kind=kind))
    candidate_results = manifest.artifact_paths.get("candidate_results")
    if isinstance(candidate_results, Mapping):
        for node_id, value in sorted(candidate_results.items()):
            if isinstance(value, str) and value.strip():
                refs.append(_artifact_ref(run_dir, value, kind=f"ts2_result_{node_id}"))
    return refs


def _ts2_result_artifact_refs(
    run_dir: Path,
    result: TS2PassThroughCandidateResult,
) -> list[FinalReportArtifactRef]:
    refs: list[FinalReportArtifactRef] = []
    for kind, value in (
        ("ts1_score", result.ts1_score_path),
        ("ts1_candidate_record", result.ts1_candidate_record_path),
        ("ts2_score", result.ts2_score_path),
        ("ts2_candidate_record", result.ts2_candidate_record_path),
        ("ts2_run_dir", result.ts2_run_dir),
        ("ts2_gate_artifact", result.ts2_gate_artifact_path),
    ):
        if value:
            refs.append(_artifact_ref(run_dir, value, kind=kind))
    for ref in result.artifact_refs:
        refs.append(_artifact_ref(run_dir, ref.path, kind=ref.kind))
    return refs


def _ts2_result_for_node(
    manifest: TS2PassThroughManifest | None,
    node_id: str,
) -> TS2PassThroughCandidateResult | None:
    if manifest is None:
        return None
    for result in manifest.candidate_results:
        if result.node_id == node_id:
            return result
    return None


def _node_has_ts1_passed_score(run_dir: Path, node: RunnerNode) -> bool:
    try:
        score = _load_model(_resolve_report_path(run_dir, node.score_path), DiscoveryScore)
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        score is not None and score.status == "passed" and score.scenario == "test_structure_1"
    )


def _build_final_report_redaction_audit(
    run_dir: Path,
    *,
    hidden_seed_ids: Iterable[int],
    source_refs: list[FinalReportArtifactRef],
) -> FinalReportRedactionAudit:
    hidden_seed_absent = True
    credentials_absent = True
    hidden_stress_absent = True
    findings: list[dict[str, Any]] = []
    scanned: list[str] = []
    for ref in source_refs:
        path = _final_report_redaction_scan_path(run_dir, ref)
        if path is None:
            hidden_seed_absent = False
            credentials_absent = False
            hidden_stress_absent = False
            findings.append(
                {
                    "path": ref.path,
                    "category": "unscannable_artifact_ref",
                    "message": "source artifact reference is outside the run directory",
                }
            )
            continue
        if not path.exists() or not path.is_file():
            continue
        scanned.append(ref.path)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(
                {
                    "path": ref.path,
                    "category": "unreadable_artifact",
                    "message": f"{type(exc).__name__}: source artifact could not be scanned",
                }
            )
            hidden_seed_absent = False
            continue
        leaked_seeds = find_seed_id_leaks(text, hidden_seed_ids)
        if leaked_seeds:
            hidden_seed_absent = False
            findings.append(
                {
                    "path": ref.path,
                    "category": "hidden_seed_leak",
                    "count": len(leaked_seeds),
                }
            )
        hidden_markers = [
            marker
            for value in _hidden_marker_scan_values(text)
            for marker in _HIDDEN_PATH_MARKERS
            if marker in value
        ]
        if hidden_markers:
            hidden_stress_absent = False
            findings.append(
                {
                    "path": ref.path,
                    "category": "hidden_path_leak",
                    "count": len(hidden_markers),
                }
            )
        credential_count = _credential_leak_count(text)
        if credential_count:
            credentials_absent = False
            findings.append(
                {
                    "path": ref.path,
                    "category": "credential_leak",
                    "count": credential_count,
                }
            )
    status = (
        "passed" if hidden_seed_absent and credentials_absent and hidden_stress_absent else "failed"
    )
    return FinalReportRedactionAudit(
        status=status,
        hidden_seed_ids_absent=hidden_seed_absent,
        credentials_absent=credentials_absent,
        hidden_stress_paths_absent=hidden_stress_absent,
        scanned_artifact_paths=sorted(dict.fromkeys(scanned)),
        findings=findings,
    )


def _final_report_redaction_scan_path(
    run_dir: Path,
    ref: FinalReportArtifactRef,
) -> Path | None:
    if ref.path.startswith(("external/", "invalid_artifact_ref/")):
        return None
    return run_dir / ref.path


def _report_blocker(kind: str, category: str, message: str, artifact_path: str) -> dict[str, Any]:
    normalized = str(message).lower()
    resolved_kind = (
        "environment"
        if kind == "environment"
        or any(marker in normalized for marker in _ENVIRONMENT_BLOCKER_MARKERS)
        else kind
    )
    blocker = {
        "kind": resolved_kind,
        "category": category,
        "message": _redact_credentials(str(message)),
        "artifact_path": artifact_path,
    }
    blocker["diagnostic"] = _report_blocker_diagnostic(
        kind=resolved_kind,
        category=category,
        artifact_path=artifact_path,
    ).model_dump(mode="json")
    return blocker


def _report_blocker_diagnostic(
    *,
    kind: str,
    category: str,
    artifact_path: str,
) -> ContractDiagnostic:
    impact = "blocked_environment" if kind == "environment" else "blocked_artifact_contract"
    return contract_diagnostic(
        code=f"FINAL_REPORT_{category.upper()}",
        severity="error",
        classification_impact=impact,
        missing_or_invalid_field=_report_blocker_field(category),
        producer=_report_blocker_producer(category),
        consumer="inventory-lab discover-final-report",
        owner=_report_blocker_owner(category, kind),
        owning_contract="src/inventory_lab/discovery/analysis.py generate_final_findings_report",
        path_or_command=artifact_path,
        redacted_remediation_hint=_report_blocker_hint(category, kind),
    )


def _report_blocker_field(category: str) -> str:
    fields = {
        "invalid_discovery_config": "discovery_config_path",
        "missing_candidate_store": "candidate_store.json",
        "malformed_candidate_store": "candidate_store.json",
        "invalid_candidate_store_node": "candidate_store[]",
        "invalid_nn_study_progress": "NNStudyProgress",
        "missing_ts2_pass_through_manifest": "ts2_stress/ts2_pass_through_manifest.json",
        "malformed_ts2_pass_through_manifest": "TS2PassThroughManifest",
        "redaction_audit_failed": "redaction_audit",
    }
    return fields.get(category, category)


def _report_blocker_producer(category: str) -> str:
    if "candidate_store" in category or category == "invalid_nn_study_progress":
        return "discover-run candidate store and NN progress resolver"
    if "ts2_pass_through" in category:
        return "discover-ts2-pass-through"
    if category == "redaction_audit_failed":
        return "final report redaction audit"
    if category == "invalid_discovery_config":
        return "configs/discovery/baseline.yaml"
    return "persisted discovery artifacts"


def _report_blocker_owner(category: str, kind: str) -> str:
    if kind == "environment":
        return "Deep Agents runtime and model credential contract"
    if "candidate_store" in category or category == "invalid_nn_study_progress":
        return "Final report candidate store contract"
    if "ts2_pass_through" in category:
        return "TS2 pass-through artifact contract"
    if category == "redaction_audit_failed":
        return "Final report redaction contract"
    return "Final report artifact contract"


def _report_blocker_hint(category: str, kind: str) -> str:
    if kind == "environment":
        return (
            "Provide the missing Deep Agents runtime or model credential without printing values."
        )
    hints = {
        "invalid_discovery_config": "Repair the discovery config schema before reporting.",
        "missing_candidate_store": "Run or restore discover-run candidate_store.json.",
        "malformed_candidate_store": "Repair candidate_store.json to a valid RunnerNode list.",
        "invalid_candidate_store_node": (
            "Regenerate candidate_store.json with valid RunnerNode entries."
        ),
        "invalid_nn_study_progress": "Repair candidate artifacts so NNStudyProgress can be built.",
        "missing_ts2_pass_through_manifest": (
            "Run discover-ts2-pass-through or restore its manifest and result artifacts."
        ),
        "malformed_ts2_pass_through_manifest": (
            "Repair the TS2 manifest to match TS2PassThroughManifest."
        ),
        "redaction_audit_failed": (
            "Remove hidden seed, hidden stress, or credential material from source artifacts."
        ),
    }
    return hints.get(category, "Repair the missing or invalid source artifact.")


def _final_report_diagnostics(
    *,
    blockers: Sequence[Mapping[str, Any]],
    candidates: Sequence[FinalReportCandidateFinding],
    promotion_package: FinalReportPromotionPackageStatus,
    source_ref_diagnostics: Sequence[ContractDiagnostic],
) -> list[ContractDiagnostic]:
    diagnostics: list[ContractDiagnostic] = []
    for blocker in blockers:
        diagnostic = blocker.get("diagnostic")
        if isinstance(diagnostic, Mapping):
            diagnostics.append(ContractDiagnostic.model_validate(diagnostic))
    for candidate in candidates:
        diagnostics.extend(candidate.diagnostics)
    diagnostics.extend(source_ref_diagnostics)
    if promotion_package.status == "blocked":
        diagnostics.append(
            contract_diagnostic(
                code="FINAL_REPORT_PROMOTION_PACKAGE_BLOCKED",
                severity="warning",
                classification_impact="none",
                missing_or_invalid_field="promotion_package.status",
                producer="inventory-lab discover-promote",
                consumer="inventory-lab discover-final-report",
                owner="Promotion package report contract",
                owning_contract=(
                    "src/inventory_lab/discovery/models.py FinalReportPromotionPackageStatus"
                ),
                path_or_command=(
                    promotion_package.artifact_refs[0].path
                    if promotion_package.artifact_refs
                    else "champion_review.json"
                ),
                redacted_remediation_hint=(
                    "Promotion remains human-gated; inspect the blocked package artifacts."
                ),
            )
        )
    return _dedupe_contract_diagnostics(diagnostics)


def _source_ref_diagnostics(
    refs: Sequence[FinalReportArtifactRef],
) -> list[ContractDiagnostic]:
    diagnostics: list[ContractDiagnostic] = []
    for ref in refs:
        if ref.hash is None:
            diagnostics.append(
                contract_diagnostic(
                    code="FINAL_REPORT_SOURCE_REF_HASH_MISSING",
                    severity="warning",
                    classification_impact="none",
                    missing_or_invalid_field="source_artifact_refs[].hash",
                    producer=ref.kind,
                    consumer="inventory-lab discover-final-report",
                    owner="Final report source citation contract",
                    owning_contract=(
                        "src/inventory_lab/discovery/models.py FinalReportArtifactRef"
                    ),
                    path_or_command=ref.path,
                    redacted_remediation_hint=(
                        "Keep report citations hash-addressed when source files are available."
                    ),
                )
            )
    return diagnostics


def _dedupe_contract_diagnostics(
    diagnostics: Sequence[ContractDiagnostic],
) -> list[ContractDiagnostic]:
    by_key = {
        (
            diagnostic.code,
            diagnostic.missing_or_invalid_field or "",
            diagnostic.path_or_command,
            diagnostic.producer,
            diagnostic.consumer,
        ): diagnostic
        for diagnostic in diagnostics
    }
    return [by_key[key] for key in sorted(by_key)]


def _artifact_ref(
    run_dir: Path,
    raw_path: str | Path | None,
    *,
    kind: str,
    candidate_visible: bool = False,
) -> FinalReportArtifactRef:
    path = _resolve_report_path(run_dir, raw_path)
    relative = _run_relative_path(run_dir, path, raw_path=raw_path)
    file_hash = _hash_path(path) if path.exists() and path.is_file() else None
    return FinalReportArtifactRef(
        kind=kind,
        path=relative,
        hash=file_hash if file_hash and len(file_hash) == 64 else None,
        hash_basis="persisted_bytes" if file_hash else None,
        candidate_visible=candidate_visible,
    )


def _resolve_report_path(run_dir: Path, raw_path: str | Path | None) -> Path:
    if raw_path is None:
        return run_dir / "missing_artifact_ref"
    raw_text = str(raw_path).strip()
    if not raw_text:
        return run_dir / "missing_artifact_ref"
    path = Path(raw_text)
    if path.is_absolute():
        return path
    direct = run_dir / path
    if direct.exists():
        return direct
    suffix = _legacy_run_suffix(run_dir, raw_text)
    if suffix is not None:
        return run_dir / suffix
    return direct


def _run_relative_path(
    run_dir: Path,
    path: Path,
    raw_path: str | Path | None = None,
) -> str:
    try:
        text = path.resolve().relative_to(run_dir.resolve()).as_posix()
    except (OSError, ValueError):
        raw_text = "" if raw_path is None else str(raw_path).replace("\\", "/")
        suffix = _legacy_run_suffix(run_dir, raw_text)
        if suffix is not None:
            text = suffix.as_posix()
        elif raw_text and not Path(raw_text).is_absolute():
            text = raw_text
        else:
            text = f"external/{_safe_path_id(path.name or 'artifact')}"
    if Path(text).is_absolute() or ".." in Path(text).parts:
        text = f"invalid_artifact_ref/{_stable_hash(text)[:16]}"
    return text


def _relative_path_or_none(run_dir: Path, raw_path: str | Path | None) -> str | None:
    if raw_path is None:
        return None
    return _run_relative_path(run_dir, _resolve_report_path(run_dir, raw_path), raw_path=raw_path)


def _legacy_run_suffix(run_dir: Path, raw_text: str) -> Path | None:
    parts = [part for part in raw_text.replace("\\", "/").split("/") if part]
    if run_dir.name not in parts:
        return None
    index = parts.index(run_dir.name)
    suffix = parts[index + 1 :]
    return Path(*suffix) if suffix else None


def _dedupe_report_refs(refs: list[FinalReportArtifactRef]) -> list[FinalReportArtifactRef]:
    by_key = {(ref.kind, ref.path): ref for ref in refs}
    return [by_key[key] for key in sorted(by_key)]


def _load_json_dict_for_report(
    path: Path,
    blockers: list[str],
    artifact_kind: str,
) -> dict[str, Any] | None:
    try:
        return _load_json_dict(path)
    except (OSError, json.JSONDecodeError):
        blockers.append(f"malformed_{artifact_kind}")
        return None


def _load_model_for_report(
    path: Path,
    model_type: type[Any],
    blockers: list[str],
    artifact_kind: str,
) -> Any | None:
    try:
        raw = _load_json_dict(path)
    except (OSError, json.JSONDecodeError):
        blockers.append(f"malformed_{artifact_kind}")
        return None
    if raw is None:
        return None
    try:
        return model_type.model_validate(raw)
    except ValidationError:
        blockers.append(f"invalid_{artifact_kind}_schema")
        return None


def _redact_final_report_payload(payload: Any, hidden_seed_ids: Iterable[int]) -> Any:
    return _redact_credentials_in_value(_redact_hidden_values(payload, hidden_seed_ids))


def _redact_hidden_values(value: Any, hidden_seed_ids: Iterable[int]) -> Any:
    hidden = sorted(
        {int(seed) for seed in hidden_seed_ids},
        key=lambda seed: len(str(seed)),
        reverse=True,
    )
    if isinstance(value, Mapping):
        return {key: _redact_hidden_values(item, hidden) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_hidden_values(item, hidden) for item in value]
    if isinstance(value, tuple):
        return [_redact_hidden_values(item, hidden) for item in value]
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


def _redact_credentials_in_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            _redact_credentials_in_value(key): _redact_credentials_in_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_credentials_in_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_credentials_in_value(item) for item in value]
    if isinstance(value, str):
        return _redact_credentials(value)
    return value


def _redact_credentials(text: str) -> str:
    redacted = text
    for pattern in _CREDENTIAL_PATTERNS:
        redacted = pattern.sub(_CREDENTIAL_TOKEN, redacted)
    return redacted


def _credential_leak_count(text: str) -> int:
    return sum(len(pattern.findall(text)) for pattern in _CREDENTIAL_PATTERNS)


def _assert_no_credential_leaks(payload: str, *, artifact_name: str) -> None:
    count = _credential_leak_count(payload)
    if count:
        raise ValueError(f"{artifact_name} leaked credential material")


def _render_final_findings_markdown(report: FinalFindingsReport) -> str:
    lines = [
        "# Final Findings Report",
        "",
        f"- Classification: {report.classification}",
        f"- Report hash: {report.report_hash}",
        f"- Candidate count: {report.summary.get('candidate_store_count')}",
        f"- Completed NN candidates: {report.summary.get('completed_nn_candidates')}",
        f"- TS2 counts: {report.summary.get('ts2_counts')}",
        f"- Promotion package status: {report.promotion_package.status}",
        f"- Redaction audit: {report.redaction_audit.status}",
        "",
        "## Candidates",
    ]
    for candidate in report.candidates:
        lines.extend(
            [
                f"- {candidate.node_id}: {candidate.ts1_status.get('status')} "
                f"TS1, {candidate.ts2_status.get('status')} TS2, "
                f"beat (s,S): {candidate.beat_configured_ss}, "
                f"beat trivial: {candidate.beat_trivial_policy}",
            ]
        )
    lines.extend(["", "## Blockers"])
    if report.blockers:
        lines.extend(
            f"- {blocker.get('kind')}:{blocker.get('category')} at {blocker.get('artifact_path')}"
            for blocker in report.blockers
        )
    else:
        lines.append("- none")
    lines.extend(["", "## Diagnostics"])
    if report.diagnostics:
        lines.extend(
            (
                f"- {diagnostic.code} [{diagnostic.severity}] "
                f"field={diagnostic.missing_or_invalid_field or 'n/a'} "
                f"producer={diagnostic.producer} consumer={diagnostic.consumer} "
                f"owner={diagnostic.owner} path={diagnostic.path_or_command}: "
                f"{diagnostic.redacted_remediation_hint}"
            )
            for diagnostic in report.diagnostics
        )
    else:
        lines.append("- none")
    lines.extend(["", "## Artifact Citations"])
    lines.extend(
        f"- {ref.kind}: {ref.path}" + (f" ({ref.hash})" if ref.hash else "")
        for ref in report.source_artifact_refs
    )
    lines.append("")
    return "\n".join(lines)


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
    commands must use :func:`run_discover_analyze`, which fails closed unless an
    agent workflow succeeds first.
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


def write_agent_analysis_report_artifacts(
    run_dir: Path,
    *,
    candidate_id: str,
    prose_summary: str,
    mechanism_interpretation: str,
    risk_wording: Sequence[str],
    hidden_seed_ids: Iterable[int],
    analysis_evidence_pack_ref: Mapping[str, Any] | None = None,
) -> AnalysisReport:
    """Write deterministic analysis artifacts from Deep Agents prose-only notes."""
    run_dir = Path(run_dir)
    hidden = list(hidden_seed_ids)
    node = CandidateStore(run_dir).get(candidate_id)
    if node is None:
        raise ValueError(f"agent analysis referenced unknown candidate: {candidate_id}")
    tree_store = (
        ExperimentTreeStore(run_dir) if (run_dir / "experiment_tree.json").exists() else None
    )
    loaded = _load_candidate_artifacts(node, run_dir=run_dir, tree_store=tree_store)
    created_at = datetime.now(UTC).isoformat()
    report = _build_analysis_report(
        loaded,
        created_at=created_at,
        hidden_seed_ids=hidden,
        human_notes=None,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
        agent_analysis_notes={
            "source": "deep_agents_analysis_prose",
            "prose_summary": prose_summary,
            "mechanism_interpretation": mechanism_interpretation,
            "risk_wording": list(risk_wording),
        },
    )
    store = DiscoveryArtifactStore(run_dir)
    relative_dir = Path("analysis") / _safe_path_id(report.candidate_id)
    analysis_report_path = store.write_json(
        relative_dir / "analysis_report.json",
        report,
        hidden_seed_ids=hidden,
        scan_for_seed_leaks=True,
    )
    markdown = _redact_hidden_details(_render_markdown_report(report), hidden)
    _assert_no_hidden_detail_leaks(markdown, hidden, artifact_name=f"{relative_dir}/report.md")
    _assert_no_credential_leaks(markdown, artifact_name=f"{relative_dir}/report.md")
    markdown_report_path = store.path_for(relative_dir / "report.md")
    markdown_report_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_report_path.write_text(markdown, encoding="utf-8")

    solution_record = _build_solution_record(
        loaded,
        report=report,
        created_at=report.created_at,
        analysis_report_path=analysis_report_path,
        markdown_report_path=markdown_report_path,
        hidden_seed_ids=hidden,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
    )
    solution_database = append_solution_database_records(
        run_dir,
        [solution_record],
        hidden_seed_ids=hidden,
    )
    candidate_results = _analysis_candidate_results_from_reports(
        run_dir,
        solution_records=solution_database.all_records,
    )
    _write_analysis_summary(
        run_dir,
        candidate_results,
        solution_database,
        hidden_seed_ids=hidden,
        analysis_evidence_pack_ref=analysis_evidence_pack_ref,
    )
    return report


def _analysis_candidate_results_from_reports(
    run_dir: Path,
    *,
    solution_records: Sequence[SolutionDatabaseRecord],
) -> list[DiscoveryAnalysisCandidateResult]:
    by_report: dict[tuple[str, str], SolutionDatabaseRecord] = {}
    for record in solution_records:
        for report_id in record.analysis_report_ids:
            by_report[(record.candidate_id, report_id)] = record

    results: list[DiscoveryAnalysisCandidateResult] = []
    for report_path in sorted((run_dir / "analysis").glob("*/analysis_report.json")):
        report = read_json_artifact(report_path, AnalysisReport)
        record = by_report.get((report.candidate_id, report.analysis_report_id))
        if record is None:
            continue
        markdown_report_path = report_path.parent / "report.md"
        if not markdown_report_path.exists():
            continue
        results.append(
            DiscoveryAnalysisCandidateResult(
                candidate_id=report.candidate_id,
                report=report,
                analysis_report_path=report_path,
                markdown_report_path=markdown_report_path,
                solution_record=record,
            )
        )
    return results


def collect_agent_analysis_result(
    run_dir: Path,
    *,
    selected_nodes: list[RunnerNode],
    agent_result: AgentWorkflowExecutionResult,
    analysis_evidence: AnalysisEvidencePackBuildResult | None = None,
) -> DiscoveryAnalysisResult:
    """Load agent-produced analysis artifacts into the public result shape."""
    run_dir = Path(run_dir)
    candidate_results: list[DiscoveryAnalysisCandidateResult] = []
    tree_store = (
        ExperimentTreeStore(run_dir) if (run_dir / "experiment_tree.json").exists() else None
    )
    hidden_seed_ids = _hidden_promotion_seed_ids(run_dir)
    analysis_evidence_pack_ref = (
        _analysis_evidence_pack_ref(analysis_evidence) if analysis_evidence is not None else None
    )
    for node in selected_nodes:
        relative_dir = Path("analysis") / _safe_path_id(node.node_id)
        analysis_report_path = run_dir / relative_dir / "analysis_report.json"
        markdown_report_path = run_dir / relative_dir / "report.md"
        if not analysis_report_path.exists():
            raise ValueError(f"agent analysis omitted report artifact: {analysis_report_path}")
        if not markdown_report_path.exists():
            raise ValueError(f"agent analysis omitted markdown artifact: {markdown_report_path}")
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
            raise ValueError(f"agent analysis omitted solution record for {node.node_id}")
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
        raise ValueError("agent analysis omitted analysis_summary.json")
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
            analysis_evidence.evidence_pack_artifact_id if analysis_evidence is not None else None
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
        agent_result=agent_result,
    )


def collect_nat_analysis_result(
    run_dir: Path,
    *,
    selected_nodes: list[RunnerNode],
    nat_result: AgentWorkflowExecutionResult,
    analysis_evidence: AnalysisEvidencePackBuildResult | None = None,
) -> DiscoveryAnalysisResult:
    """Legacy NAT compatibility wrapper for analysis result collection."""
    return collect_agent_analysis_result(
        run_dir,
        selected_nodes=selected_nodes,
        agent_result=nat_result,
        analysis_evidence=analysis_evidence,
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


def _validate_agent_analysis_evidence_citations(
    agent_result: AgentWorkflowExecutionResult,
    analysis_evidence: AnalysisEvidencePackBuildResult,
) -> None:
    expected_artifact_id = analysis_evidence.evidence_pack_artifact_id
    expected_id = analysis_evidence.evidence_pack.evidence_pack_id
    expected_hash = analysis_evidence.evidence_pack.evidence_pack_hash
    for trace in agent_result.traces:
        if expected_artifact_id not in trace.input_artifact_ids:
            raise ValueError(
                f"agent analysis trace did not cite analysis evidence pack: {trace.trace_id}"
            )
        if trace.telemetry.get("analysis_evidence_pack_id") != expected_id:
            raise ValueError(
                f"agent analysis trace did not cite analysis_evidence_pack_id: {trace.trace_id}"
            )
        if trace.telemetry.get("analysis_evidence_pack_hash") != expected_hash:
            raise ValueError(
                f"agent analysis trace did not cite analysis_evidence_pack_hash: {trace.trace_id}"
            )


def _validate_nat_analysis_evidence_citations(
    nat_result: AgentWorkflowExecutionResult,
    analysis_evidence: AnalysisEvidencePackBuildResult,
) -> None:
    """Legacy NAT compatibility wrapper for trace citation validation."""
    _validate_agent_analysis_evidence_citations(nat_result, analysis_evidence)


def _merge_agent_analysis_results(
    agent_results: list[AgentWorkflowExecutionResult],
) -> AgentWorkflowExecutionResult:
    if not agent_results:
        raise ValueError("agent analysis produced no workflow results")
    first = agent_results[0]
    traces = [trace for result in agent_results for trace in result.traces]
    return AgentWorkflowExecutionResult(
        workflow_config_path=first.workflow_config_path,
        run_dir=first.run_dir,
        output_artifact_ids=list(first.output_artifact_ids),
        traces=traces,
        trace_path=agent_results[-1].trace_path,
        agent_runtime=first.agent_runtime,
    )


def _merge_nat_analysis_results(
    nat_results: list[AgentWorkflowExecutionResult],
) -> AgentWorkflowExecutionResult:
    """Legacy NAT compatibility wrapper for merged analysis workflow results."""
    return _merge_agent_analysis_results(nat_results)


def _is_legacy_nat_workflow_config(path: Path | str | None) -> bool:
    if path is None:
        return False
    return "configs/discovery/nat" in Path(path).as_posix()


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
    if ts1_claim_gate.get("required") and not ts1_claim_gate.get(
        "representation_ranking_claim_allowed"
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
    mismatched = [field for field in fields if getattr(report, field) != getattr(expected, field)]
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
    if ts1_claim_gate.get("required") and not ts1_claim_gate.get(
        "representation_ranking_claim_allowed"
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
    leaked_markers = [
        marker
        for value in _hidden_marker_scan_values(rendered)
        for marker in _HIDDEN_PATH_MARKERS
        if marker in value
    ]
    if leaked_markers:
        raise ValueError(f"{artifact_name} leaked hidden path markers: {leaked_markers}")


def _hidden_marker_scan_values(payload: str) -> list[str]:
    try:
        raw = json.loads(payload)
    except json.JSONDecodeError:
        return [payload]
    return list(_iter_string_values(raw))


def _iter_string_values(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_string_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_string_values(item)
    elif isinstance(value, str):
        yield value


__all__ = [
    "DiscoveryAnalysisCandidateResult",
    "DiscoveryAnalysisResult",
    "collect_nat_analysis_result",
    "generate_final_findings_report",
    "run_discover_analyze",
]
