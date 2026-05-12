"""Phase 4 evaluator-owned scoring and gate artifact helpers.

The helpers in this module consume score artifacts produced by the evaluator.
They do not define simulator transitions, rewards, costs, feasibility, demand,
lead times, or KPIs.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import (
    DiscoveryCascadeConfig,
    DiscoveryGateConfig,
    DiscoveryScoringConfig,
)

from .models import (
    CandidateRecord,
    DiscoveryScore,
    EvaluationGateResult,
    GateResultStatus,
)


@dataclass(frozen=True)
class EscalationDecision:
    """Decision about whether the cascade should run the next gate."""

    should_continue: bool
    reason: str


def enrich_score_metrics(
    score: DiscoveryScore,
    scoring: DiscoveryScoringConfig,
) -> DiscoveryScore:
    """Add Phase 4 derived scoring metrics without changing the primary metric."""
    metrics = dict(score.metrics)
    std_total_cost = metrics.get("std_total_cost")
    if std_total_cost is not None and math.isfinite(std_total_cost):
        metrics.setdefault("variance_total_cost", float(std_total_cost) ** 2)

    weighted = weighted_preference_score(
        {
            **metrics,
            "runtime_sec": float(score.runtime_sec),
            "peak_memory_bytes": float(score.peak_memory_bytes),
        },
        scoring,
    )
    if weighted is not None:
        metrics["weighted_preference_score"] = weighted
    return score.model_copy(update={"metrics": metrics})


def weighted_preference_score(
    metrics: dict[str, float],
    scoring: DiscoveryScoringConfig,
) -> float | None:
    """Return a lower-is-better weighted score when preferences are configured."""
    if not scoring.user_preference_weights:
        return None
    value = 0.0
    used = False
    for metric, weight in scoring.user_preference_weights.items():
        metric_value = metrics.get(metric)
        if metric_value is None or not math.isfinite(metric_value):
            continue
        direction = -1.0 if metric in scoring.higher_is_better else 1.0
        value += float(weight) * direction * float(metric_value)
        used = True
    return value if used else None


def build_pareto_vector(
    score: DiscoveryScore,
    scoring: DiscoveryScoringConfig,
) -> dict[str, float]:
    """Build a lower-is-better Pareto vector from available score metrics."""
    source = dict(score.metrics)
    source.setdefault("runtime_sec", float(score.runtime_sec))
    source.setdefault("peak_memory_bytes", float(score.peak_memory_bytes))
    vector: dict[str, float] = {}
    for metric in scoring.pareto_metrics:
        value = source.get(metric)
        if value is None or not math.isfinite(value):
            continue
        if metric in scoring.higher_is_better:
            value = -float(value)
        elif metric in scoring.lower_is_better:
            value = float(value)
        else:
            value = float(value)
        vector[metric] = value
    return vector


def build_component_kpis(score: DiscoveryScore) -> dict[str, Any]:
    """Return Phase 4 component KPI coverage from score and runtime metadata."""
    metrics = score.metrics

    def metric_payload(
        metric: str,
        *,
        direction: str,
        source_key: str | None = None,
    ) -> dict[str, Any]:
        key = source_key or metric
        value = metrics.get(key)
        return {
            "available": value is not None and math.isfinite(value),
            "value": float(value) if value is not None and math.isfinite(value) else None,
            "source": "score.metrics",
            "direction": direction,
        }

    return {
        "fill_rate": metric_payload("fill_rate", direction="higher_is_better"),
        "service_level": metric_payload("service_level", direction="higher_is_better"),
        "lost_sales": metric_payload("lost_sales", direction="lower_is_better"),
        "inventory_turns": metric_payload("inventory_turns", direction="higher_is_better"),
        "working_capital": metric_payload("working_capital", direction="lower_is_better"),
        "runtime": {
            "available": True,
            "value": float(score.runtime_sec),
            "source": "score.runtime_sec",
            "direction": "lower_is_better",
        },
        "memory": {
            "available": True,
            "value": float(score.peak_memory_bytes),
            "source": "score.peak_memory_bytes",
            "direction": "lower_is_better",
        },
        "variance": metric_payload(
            "variance", source_key="variance_total_cost", direction="lower_is_better"
        ),
        "var_95": metric_payload("var_95", direction="lower_is_better"),
        "cvar_95": metric_payload("cvar_95", direction="lower_is_better"),
        "reproducibility": {
            "available": True,
            "value": score.failure_category != "unreproducible_artifact",
            "source": "evaluator failure category",
            "direction": "required_guardrail",
        },
        "complexity": metric_payload("complexity", direction="lower_is_better"),
        "maintainability": metric_payload("maintainability", direction="higher_is_better"),
    }


def escalation_decision(
    score: DiscoveryScore,
    *,
    current_gate: DiscoveryGateConfig,
    next_gate: DiscoveryGateConfig | None,
    cascade: DiscoveryCascadeConfig,
    scoring: DiscoveryScoringConfig,
) -> EscalationDecision:
    """Decide whether a passed gate is promising enough for the next gate."""
    if next_gate is None:
        return EscalationDecision(False, "cascade_complete")
    if score.status != "passed":
        reason = (
            "continue_after_failed_gate"
            if not cascade.stop_on_failed_gate
            else "stopped_failed_gate"
        )
        return EscalationDecision(
            not cascade.stop_on_failed_gate,
            reason,
        )
    next_kind = next_gate.kind or next_gate.name
    if cascade.require_non_worse_for_expensive_gates and next_kind in set(
        cascade.expensive_gate_kinds
    ):
        comparison = score.baseline_comparisons[0] if score.baseline_comparisons else None
        if comparison is None:
            return EscalationDecision(False, "stopped_missing_baseline_comparison")
        if comparison.percent_delta_mean_total_cost > scoring.max_percent_delta_for_escalation:
            return EscalationDecision(False, "stopped_not_promising")
    current_kind = current_gate.kind or current_gate.name
    return EscalationDecision(True, f"escalated_from_{current_kind}_to_{next_kind}")


def build_evaluation_gate_result(
    *,
    score: DiscoveryScore,
    candidate_record: CandidateRecord,
    gate: DiscoveryGateConfig,
    scoring: DiscoveryScoringConfig,
    artifact_paths: dict[str, str],
    escalation_reason: str | None = None,
) -> EvaluationGateResult:
    """Create a structured Phase 4 gate result from one score artifact."""
    gate_result = _score_gate_result(score, gate)
    status = _gate_status(score, gate_result)
    gate_config_hash = stable_hash(gate.model_dump(mode="json"))
    score_hash = stable_hash(score.model_dump(mode="json"))
    candidate_record_hash = stable_hash(candidate_record.model_dump(mode="json"))
    payload = {
        "gate": gate.model_dump(mode="json"),
        "score_hash": score_hash,
        "candidate_record_hash": candidate_record_hash,
    }
    gate_result_id = f"gate_{stable_hash(payload)[:16]}"
    common_random_numbers = (
        score.baseline_comparisons[0].common_random_numbers if score.baseline_comparisons else None
    )
    return EvaluationGateResult(
        gate_result_id=gate_result_id,
        candidate_id=score.candidate_id,
        gate_name=gate.name,
        gate_kind=gate.kind or gate.name,
        status=status,
        seed_split=gate.seed_split,
        scenario=score.scenario,
        primary_metric=score.primary_metric,
        metrics=score.metrics,
        component_kpis=build_component_kpis(score),
        baseline_comparisons=score.baseline_comparisons,
        failure_category=score.failure_category,
        failure_reason=score.failure_reason,
        runtime_sec=gate_result.runtime_sec if gate_result is not None else score.runtime_sec,
        peak_memory_bytes=(
            gate_result.peak_memory_bytes if gate_result is not None else score.peak_memory_bytes
        ),
        hardware=score.hardware,
        artifact_paths=artifact_paths,
        gate_config_hash=gate_config_hash,
        resolved_config_hash=candidate_record.hashes.resolved_config,
        score_hash=score_hash,
        candidate_record_hash=candidate_record_hash,
        common_random_numbers=common_random_numbers,
        pareto_vector=build_pareto_vector(score, scoring),
        guardrail_results={
            "hard_governance_failure": score.status == "failed",
            "failure_category": score.failure_category,
            "primary_metric_preserved": score.primary_metric == "mean_total_cost",
        },
        reproducibility_check=_reproducibility_check(artifact_paths),
        statistical_notes=(
            "Primary ranking metric remains simulator-owned mean_total_cost; "
            "Pareto vector is a lower-is-better selector/reporting view."
        ),
        escalation_decision=escalation_reason,
    )


def build_skipped_evaluation_gate_result(
    *,
    score: DiscoveryScore,
    candidate_record: CandidateRecord,
    gate: DiscoveryGateConfig,
    scoring: DiscoveryScoringConfig,
    artifact_paths: dict[str, str],
    escalation_reason: str,
) -> EvaluationGateResult:
    """Create a structured skipped gate artifact for a cascade gate not reached."""
    gate_config_hash = stable_hash(gate.model_dump(mode="json"))
    score_hash = stable_hash(score.model_dump(mode="json"))
    candidate_record_hash = stable_hash(candidate_record.model_dump(mode="json"))
    payload = {
        "gate": gate.model_dump(mode="json"),
        "score_hash": score_hash,
        "candidate_record_hash": candidate_record_hash,
        "escalation_reason": escalation_reason,
    }
    return EvaluationGateResult(
        gate_result_id=f"gate_{stable_hash(payload)[:16]}",
        candidate_id=score.candidate_id,
        gate_name=gate.name,
        gate_kind=gate.kind or gate.name,
        status="skipped",
        seed_split=gate.seed_split,
        scenario=score.scenario,
        primary_metric=score.primary_metric,
        metrics=score.metrics,
        component_kpis=build_component_kpis(score),
        baseline_comparisons=score.baseline_comparisons,
        failure_category=score.failure_category,
        failure_reason=f"cascade stopped before this gate: {escalation_reason}",
        runtime_sec=0.0,
        peak_memory_bytes=0,
        hardware=score.hardware,
        artifact_paths=artifact_paths,
        gate_config_hash=gate_config_hash,
        resolved_config_hash=candidate_record.hashes.resolved_config,
        score_hash=score_hash,
        candidate_record_hash=candidate_record_hash,
        common_random_numbers=(
            score.baseline_comparisons[0].common_random_numbers
            if score.baseline_comparisons
            else None
        ),
        pareto_vector=build_pareto_vector(score, scoring),
        guardrail_results={
            "hard_governance_failure": score.status == "failed",
            "failure_category": score.failure_category,
            "primary_metric_preserved": score.primary_metric == "mean_total_cost",
            "not_reached": True,
        },
        reproducibility_check=_reproducibility_check(artifact_paths),
        statistical_notes=(
            "Gate was not executed because the configured cascade stopped earlier; "
            "primary ranking metric remains simulator-owned mean_total_cost."
        ),
        escalation_decision=escalation_reason,
    )


def write_evaluation_gate_result(
    run_dir: Path,
    gate_result: EvaluationGateResult,
) -> Path:
    """Persist a Phase 4 gate artifact under ``run_dir/gates``."""
    path = run_dir / "gates" / f"{gate_result.gate_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(gate_result.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _reproducibility_check(artifact_paths: dict[str, str]) -> dict[str, Any]:
    required = (
        "score",
        "candidate_record",
        "resolved_discovery_config",
        "discovery_gate_catalog",
    )
    optional_for_failures = ("resolved_experiment_config",)
    present = {key: key in artifact_paths for key in required}
    return {
        "manifest_artifact": artifact_paths.get("manifest"),
        "required_artifacts_present": present,
        "resolved_experiment_config_present": any(
            key in artifact_paths for key in optional_for_failures
        ),
        "has_seed_bundle_name": "seed_bundle" in artifact_paths,
        "has_candidate_snapshot_or_builtin_ref": "candidate_snapshot" in artifact_paths
        or "run_dir" in artifact_paths,
    }


def _score_gate_result(score: DiscoveryScore, gate: DiscoveryGateConfig) -> Any | None:
    for gate_result in reversed(score.gates):
        if gate_result.name == gate.name:
            return gate_result
    return None


def _gate_status(score: DiscoveryScore, gate_result: Any | None) -> GateResultStatus:
    if gate_result is None:
        return "blocked" if score.status == "failed" else "skipped"
    if score.status == "passed" and gate_result.status == "passed":
        return "passed"
    if gate_result.status == "skipped":
        return "skipped"
    return "failed" if gate_result.status == "failed" else "blocked"
