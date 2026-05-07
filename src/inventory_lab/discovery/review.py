"""Pre-simulation discovery review records.

Review artifacts are governance evidence only. They reject or accept candidate
code before simulator rollout, but they do not define transition, feasibility,
cost, reward, KPI, or final-ranking semantics.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from inventory_lab.config.discovery import (
    DiscoveryConfig,
    DiscoverySeedBundleConfig,
)
from inventory_lab.envs.observations import ObservationConfig
from inventory_lab.policies.ss_policy import SSPolicy
from inventory_lab.run import _resolve_and_validate

from .candidates import build_candidate_context, load_candidate_from_ref
from .models import (
    CandidateMetadata,
    FailureCategory,
    GateResult,
    ReviewRecord,
    ReviewRecordStatus,
)
from .runtime_guard import CandidateExecutionError
from .seed_visibility import find_seed_id_leaks
from .static_scan import StaticFinding, StaticScanResult


@dataclass(frozen=True)
class DiscoveryReviewResult:
    """Returned by ``run_discover_review``."""

    review_record: ReviewRecord
    run_dir: Path
    review_path: Path


def run_discover_review(
    discovery_config_path: Path,
    *,
    candidate: str,
    output: Path,
    gate_name: str | None = None,
    task_packet_id: str | None = None,
) -> DiscoveryReviewResult:
    """Review one candidate and write a ``ReviewRecord`` without simulation."""
    from .evaluator import (  # Imported lazily to avoid evaluator/review cycles.
        _action_decode_settings,
        _build_gate_experiment_config,
        _candidate_artifact_dir,
        _candidate_id,
        _candidate_visible_prompt_summary,
        _normalize_candidate_metadata,
        _run_static_scan,
        _seed_bundle_path,
        _select_gate,
        _smoke_candidate_interface,
        _snapshot_candidate,
        _validate_candidate_metadata,
        load_discovery_config,
        load_seed_bundle,
    )

    wall_start = time.perf_counter()
    discovery_config = load_discovery_config(discovery_config_path)
    selected_gate = _select_gate(discovery_config, gate_name)
    seed_bundle = load_seed_bundle(_seed_bundle_path(discovery_config, selected_gate.seed_split))
    run_dir, review_output_path = _resolve_review_output_paths(output)
    run_dir.mkdir(parents=True, exist_ok=True)

    candidate_id = _candidate_id(candidate)
    candidate_snapshot = _snapshot_candidate(candidate, run_dir)
    candidate_artifact_dir = _candidate_artifact_dir(run_dir, candidate_id)
    candidate_artifact_dir.mkdir(parents=True, exist_ok=True)

    static_scan_result = _run_static_scan(candidate, discovery_config)
    metadata_payload: dict[str, Any] | None = None
    candidate_metadata: CandidateMetadata | None = None
    resolved_task_packet_id = task_packet_id
    failure_category: FailureCategory | None = None
    failure_reason: str | None = None
    status: ReviewRecordStatus = "accepted"

    try:
        if not static_scan_result.passed:
            finding = static_scan_result.findings[0]
            raise CandidateExecutionError(finding.category, static_scan_result.failure_reason())

        experiment_config = _build_gate_experiment_config(
            discovery_config,
            selected_gate,
            seed_bundle,
        )
        action_decode = _action_decode_settings(experiment_config)
        device, graph = _resolve_and_validate(
            experiment_config,
            device_override=selected_gate.budget.device,
        )
        obs_config = ObservationConfig(episode_length=experiment_config.simulator.episode_horizon)
        baseline_policy = SSPolicy(experiment_config.policy, graph)
        context = build_candidate_context(
            scenario=discovery_config.target.scenario,
            seed_split=selected_gate.seed_split,
            device=device,
            batch_size=experiment_config.simulator.num_envs,
            episode_horizon=experiment_config.simulator.episode_horizon,
            artifact_dir=candidate_artifact_dir,
            graph=graph,
            ss_policy=baseline_policy,
            obs_config=obs_config,
        )
        loaded_candidate = load_candidate_from_ref(candidate, context)
        metadata_payload = dict(loaded_candidate.metadata)
        resolved_task_packet_id = resolved_task_packet_id or _metadata_task_packet_id(
            metadata_payload
        )
        candidate_metadata = _normalize_candidate_metadata(
            loaded_candidate,
            discovery_config,
            selected_gate,
        )
        _validate_candidate_metadata(candidate_metadata, discovery_config)
        assert_candidate_does_not_reference_hidden_seeds(
            candidate=candidate,
            metadata=metadata_payload,
            discovery_config=discovery_config,
        )
        _smoke_candidate_interface(
            loaded_candidate,
            context,
            candidate_metadata,
            graph,
            action_decode,
        )
        prompt_summary = _candidate_visible_prompt_summary(discovery_config, seed_bundle)
        assert_candidate_visible_text_has_no_hidden_seeds(discovery_config, prompt_summary)
    except CandidateExecutionError as exc:
        status = "rejected"
        failure_category = exc.category
        failure_reason = exc.reason
    except torch.cuda.OutOfMemoryError as exc:
        status = "blocked"
        failure_category = "memory_budget_exceeded"
        failure_reason = str(exc)
    except Exception as exc:
        status = "blocked"
        failure_category = "simulator_invariant_failed"
        failure_reason = f"{type(exc).__name__}: {exc}"

    review_record = build_review_record(
        candidate_id=candidate_id,
        candidate=candidate,
        task_packet_id=resolved_task_packet_id or "legacy_direct_evaluate",
        run_dir=run_dir,
        candidate_snapshot=candidate_snapshot,
        candidate_artifact_dir=candidate_artifact_dir,
        status=status,
        static_scan_result=static_scan_result,
        metadata=metadata_payload,
        candidate_metadata=candidate_metadata,
        failure_category=failure_category,
        failure_reason=failure_reason,
        runtime_sec=time.perf_counter() - wall_start,
    )
    review_path = write_review_record(run_dir, review_record, path=review_output_path)
    return DiscoveryReviewResult(
        review_record=review_record,
        run_dir=run_dir,
        review_path=review_path,
    )


def build_review_record(
    *,
    candidate_id: str,
    candidate: str,
    task_packet_id: str,
    run_dir: Path,
    candidate_snapshot: Path | None,
    candidate_artifact_dir: Path,
    status: ReviewRecordStatus,
    static_scan_result: StaticScanResult,
    metadata: dict[str, Any] | None,
    candidate_metadata: CandidateMetadata | None,
    failure_category: FailureCategory | None,
    failure_reason: str | None,
    runtime_sec: float,
) -> ReviewRecord:
    """Build a deterministic-shape review record for accepted or rejected code."""
    failure_categories = [failure_category] if failure_category is not None else []
    sanitized_reason = _sanitized_failure_reason(failure_category, failure_reason)
    check_results = _check_results(
        status=status,
        static_scan_result=static_scan_result,
        candidate_metadata=candidate_metadata,
        failure_category=failure_category,
        failure_reason=sanitized_reason,
        runtime_sec=runtime_sec,
    )
    metadata_complete = candidate_metadata is not None
    no_simulator_semantics = failure_category != "semantic_drift"
    no_evaluator_loopholes = failure_category != "forbidden_side_effect"
    no_hidden_seed_access = failure_category != "hidden_seed_access"
    no_hidden_cpu_sync = failure_category != "hidden_cpu_sync"
    side_effect_status = "failed" if failure_category == "forbidden_side_effect" else "passed"
    if status == "blocked" and failure_category is None:
        side_effect_status = "not_run"

    artifact_paths = {
        "run_dir": str(run_dir),
        "candidate_artifact_dir": str(candidate_artifact_dir),
    }
    if not candidate.startswith("builtin:"):
        artifact_paths["candidate_source"] = str(Path(candidate))
    if candidate_snapshot is not None:
        artifact_paths["candidate_snapshot"] = str(candidate_snapshot)

    metadata_payload = metadata or {}
    normalized_metadata = (
        candidate_metadata.model_dump(mode="json") if candidate_metadata is not None else {}
    )
    base_payload: dict[str, Any] = {
        "schema_version": 1,
        "review_id": _review_id(candidate_id, task_packet_id),
        "created_at": datetime.now(UTC).isoformat(),
        "candidate_id": candidate_id,
        "task_packet_id": task_packet_id,
        "review_status": status,
        "check_results": check_results,
        "failure_categories": failure_categories,
        "candidate_metadata_complete": metadata_complete,
        "no_simulator_semantic_changes": no_simulator_semantics,
        "no_evaluator_loopholes": no_evaluator_loopholes,
        "no_hidden_seed_access": no_hidden_seed_access,
        "no_hidden_cpu_sync": no_hidden_cpu_sync,
        "side_effect_boundary_status": side_effect_status,
        "reviewed_artifact_paths": artifact_paths,
        "candidate_code_hash": _candidate_code_hash(candidate),
        "candidate_config_hash": _hash_json(metadata_payload),
        "metadata_hash": _hash_json(normalized_metadata),
        "review_hash": "",
        "static_findings": [_finding_payload(finding) for finding in static_scan_result.findings],
    }
    base_payload["review_hash"] = _hash_json(
        {key: value for key, value in base_payload.items() if key != "review_hash"}
    )
    return ReviewRecord(**base_payload)


def write_review_record(
    run_dir: Path,
    review_record: ReviewRecord,
    *,
    path: Path | None = None,
) -> Path:
    """Write ``review_record`` under ``reviews/`` in the evaluator run dir."""
    from .artifacts import write_json_artifact

    resolved_path = path or run_dir / "reviews" / f"{review_record.review_id}.json"
    return write_json_artifact(resolved_path, review_record)


def review_gate_result(review_record: ReviewRecord, review_path: Path) -> GateResult:
    """Represent review status in score gate history."""
    return GateResult(
        name="hard_review",
        runtime_sec=float(review_record.check_results.get("runtime_sec", 0.0)),
        peak_memory_bytes=0,
        status="passed" if review_record.review_status == "accepted" else "failed",
        details={
            "kind": "hard_review",
            "review_status": review_record.review_status,
            "failure_categories": list(review_record.failure_categories),
            "review_record": str(review_path),
        },
    )


def assert_candidate_does_not_reference_hidden_seeds(
    *,
    candidate: str,
    metadata: dict[str, Any],
    discovery_config: DiscoveryConfig,
) -> None:
    """Reject candidate-visible code/metadata that names hidden promotion seeds."""
    promotion = _load_promotion_seed_bundle(discovery_config)
    if not promotion.seed_ids:
        return
    payloads: list[Any] = [metadata]
    if not candidate.startswith("builtin:"):
        path = Path(candidate)
        if path.exists():
            payloads.append(path.read_text(encoding="utf-8"))
    for payload in payloads:
        if find_seed_id_leaks(payload, promotion.seed_ids):
            raise CandidateExecutionError(
                "hidden_seed_access",
                "candidate source or metadata references hidden promotion seed IDs",
            )


def assert_candidate_visible_text_has_no_hidden_seeds(
    discovery_config: DiscoveryConfig,
    text: str,
) -> None:
    """Reject candidate-visible evaluator text that names hidden promotion seeds."""
    promotion = _load_promotion_seed_bundle(discovery_config)
    if find_seed_id_leaks(text, promotion.seed_ids):
        raise CandidateExecutionError(
            "hidden_seed_access",
            "candidate-visible text references hidden promotion seed IDs",
        )


def _load_promotion_seed_bundle(discovery_config: DiscoveryConfig) -> DiscoverySeedBundleConfig:
    from .evaluator import load_seed_bundle

    return load_seed_bundle(discovery_config.seeds.promotion)


def _resolve_review_output_paths(output: Path) -> tuple[Path, Path | None]:
    if output.suffix == ".json":
        return output.with_suffix(""), output
    return output, None


def _check_results(
    *,
    status: ReviewRecordStatus,
    static_scan_result: StaticScanResult,
    candidate_metadata: CandidateMetadata | None,
    failure_category: FailureCategory | None,
    failure_reason: str | None,
    runtime_sec: float,
) -> dict[str, Any]:
    metadata_status = "passed" if candidate_metadata is not None else "failed"
    interface_status = "passed" if status == "accepted" else "not_run"
    if failure_category in {"invalid_interface", "shape_or_device_mismatch", "nan_or_inf"}:
        interface_status = "failed"
    hidden_seed_status = "failed" if failure_category == "hidden_seed_access" else "passed"
    side_effect_status = "failed" if failure_category == "forbidden_side_effect" else "passed"
    simulator_semantics_status = "failed" if failure_category == "semantic_drift" else "passed"
    hidden_cpu_sync_status = "failed" if failure_category == "hidden_cpu_sync" else "passed"
    results: dict[str, Any] = {
        "review_status": status,
        "runtime_sec": runtime_sec,
        "static_scan": {
            "status": "passed" if static_scan_result.passed else "failed",
            "finding_count": len(static_scan_result.findings),
        },
        "metadata_complete": {"status": metadata_status},
        "interface_shape_device_dtype": {"status": interface_status},
        "simulator_semantic_changes": {"status": simulator_semantics_status},
        "evaluator_loopholes": {"status": side_effect_status},
        "hidden_seed_access": {"status": hidden_seed_status},
        "hidden_cpu_sync": {"status": hidden_cpu_sync_status},
        "side_effect_boundary": {"status": side_effect_status},
    }
    if failure_category is not None:
        results["failure"] = {
            "category": failure_category,
            "reason": failure_reason or "candidate failed review",
        }
    return results


def _sanitized_failure_reason(
    failure_category: FailureCategory | None,
    failure_reason: str | None,
) -> str | None:
    if failure_category == "hidden_seed_access":
        return "candidate-visible artifact referenced hidden promotion seed IDs"
    return failure_reason


def _finding_payload(finding: StaticFinding) -> dict[str, Any]:
    return {
        "category": finding.category,
        "message": finding.message,
        "line": finding.line,
    }


def _metadata_task_packet_id(metadata: dict[str, Any] | None) -> str | None:
    if not metadata:
        return None
    value = metadata.get("task_packet_id")
    if isinstance(value, str) and value.strip():
        return value
    return None


def _review_id(candidate_id: str, task_packet_id: str) -> str:
    digest = hashlib.sha256(f"{candidate_id}:{task_packet_id}".encode()).hexdigest()
    return f"review_{digest[:16]}"


def _candidate_code_hash(candidate: str) -> str:
    if candidate.startswith("builtin:"):
        return hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    path = Path(candidate)
    if not path.exists():
        return hashlib.sha256(candidate.encode("utf-8")).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_json(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


__all__ = [
    "DiscoveryReviewResult",
    "assert_candidate_does_not_reference_hidden_seeds",
    "assert_candidate_visible_text_has_no_hidden_seeds",
    "build_review_record",
    "review_gate_result",
    "run_discover_review",
    "write_review_record",
]
