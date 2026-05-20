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
from .constants import REQUIRED_REVIEW_AGENT_PROFILE
from .models import (
    CandidateMetadata,
    CodingTaskPacket,
    FailureCategory,
    GateResult,
    ReviewRecord,
    ReviewRecordStatus,
)
from .prompts import stable_hash
from .runtime_guard import CandidateExecutionError
from .seed_visibility import find_seed_id_leaks
from .static_scan import StaticFinding, StaticScanResult


@dataclass(frozen=True)
class DiscoveryReviewResult:
    """Returned by ``run_discover_review``."""

    review_record: ReviewRecord
    run_dir: Path
    review_path: Path


@dataclass(frozen=True)
class TaskPacketProvenanceArtifact:
    """Resolved task-packet artifact used to validate workbench candidate lineage."""

    task_packet: CodingTaskPacket
    path: Path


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
        _gate_scenario,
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
    task_packet_artifact: TaskPacketProvenanceArtifact | None = None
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
            scenario=_gate_scenario(discovery_config, selected_gate),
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
        task_packet_artifact = load_task_packet_provenance_artifact(
            resolved_task_packet_id,
            run_dir=run_dir,
            candidate=candidate,
        )
        if task_packet_artifact is not None:
            resolved_task_packet_id = task_packet_artifact.task_packet.task_packet_id
            validate_task_packet_provenance_artifact(
                task_packet_artifact.task_packet,
                metadata=metadata_payload,
                candidate_metadata=candidate_metadata,
                discovery_config=discovery_config,
            )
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
        prompt_summary = _candidate_visible_prompt_summary(
            discovery_config,
            seed_bundle,
            gate=selected_gate,
        )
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
        task_packet_path=task_packet_artifact.path if task_packet_artifact is not None else None,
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
    task_packet_path: Path | None = None,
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
        task_packet_path=task_packet_path,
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
    if task_packet_path is not None:
        artifact_paths["task_packet"] = str(task_packet_path)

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
        "review_agent_profile": REQUIRED_REVIEW_AGENT_PROFILE,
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
    task_packet_path: Path | None,
) -> dict[str, Any]:
    metadata_status = "passed" if candidate_metadata is not None else "failed"
    interface_status = "passed" if status == "accepted" else "not_run"
    if failure_category in {"invalid_interface", "shape_or_device_mismatch", "nan_or_inf"}:
        interface_status = "failed"
    hidden_seed_status = "failed" if failure_category == "hidden_seed_access" else "passed"
    side_effect_status = "failed" if failure_category == "forbidden_side_effect" else "passed"
    simulator_semantics_status = "failed" if failure_category == "semantic_drift" else "passed"
    hidden_cpu_sync_status = "failed" if failure_category == "hidden_cpu_sync" else "passed"
    task_packet_status = "not_found"
    if task_packet_path is not None:
        task_packet_status = "failed" if failure_category == "unreproducible_artifact" else "passed"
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
        "task_packet_provenance": {"status": task_packet_status},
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


def load_task_packet_provenance_artifact(
    task_packet_id: str | None,
    *,
    run_dir: Path,
    candidate: str,
) -> TaskPacketProvenanceArtifact | None:
    """Load a referenced task packet from the evaluator run or candidate workbench."""
    if task_packet_id is None or task_packet_id == "legacy_direct_evaluate":
        return None

    for path in _task_packet_candidate_paths(task_packet_id, run_dir=run_dir, candidate=candidate):
        if not path.exists():
            continue
        from .artifacts import read_json_artifact

        try:
            task_packet = read_json_artifact(path, CodingTaskPacket)
        except Exception as exc:
            raise CandidateExecutionError(
                "unreproducible_artifact",
                f"task packet artifact is not schema-valid: {type(exc).__name__}",
            ) from exc
        if task_packet.task_packet_id != task_packet_id:
            raise CandidateExecutionError(
                "unreproducible_artifact",
                "task packet artifact ID does not match candidate metadata",
            )
        return TaskPacketProvenanceArtifact(task_packet=task_packet, path=path)
    return None


def _task_packet_candidate_paths(
    task_packet_id: str,
    *,
    run_dir: Path,
    candidate: str,
) -> list[Path]:
    roots = [run_dir]
    if not candidate.startswith("builtin:"):
        candidate_path = Path(candidate)
        roots.extend(_candidate_workbench_roots(candidate_path))

    paths: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        path = root / "task_packets" / f"{task_packet_id}.json"
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            paths.append(path)
    return paths


def _candidate_workbench_roots(candidate_path: Path) -> list[Path]:
    roots: list[Path] = []
    parents = [candidate_path.parent, *candidate_path.parents]
    for parent in parents:
        if parent.name == "candidates":
            roots.append(parent.parent)
        if parent.parent.name == "candidates":
            roots.append(parent.parent.parent)
    return roots


def validate_task_packet_provenance_artifact(
    task_packet: CodingTaskPacket,
    *,
    metadata: dict[str, Any],
    candidate_metadata: CandidateMetadata,
    discovery_config: DiscoveryConfig,
) -> None:
    """Validate candidate metadata against a resolved task-packet artifact."""
    _validate_task_packet_hash(task_packet)

    hidden_seeds = _load_promotion_seed_bundle(discovery_config).seed_ids
    if find_seed_id_leaks(task_packet.model_dump(mode="json"), hidden_seeds):
        raise CandidateExecutionError(
            "hidden_seed_access",
            "task packet artifact references hidden promotion seed IDs",
        )

    required_fields = ("task_packet_id", "idea_ids", "selector_decision_id")
    missing = [field for field in required_fields if field not in metadata]
    if missing:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"candidate metadata missing task-packet provenance field(s): {missing}",
        )

    if metadata["task_packet_id"] != task_packet.task_packet_id:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate metadata task_packet_id does not match task packet artifact",
        )
    if metadata["selector_decision_id"] != task_packet.selector_decision_id:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate metadata selector_decision_id does not match task packet artifact",
        )

    idea_ids = metadata["idea_ids"]
    if not isinstance(idea_ids, list) or any(not isinstance(item, str) for item in idea_ids):
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate metadata idea_ids must be a list of task-packet idea IDs",
        )
    if sorted(idea_ids) != sorted(task_packet.idea_ids):
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate metadata idea_ids do not match task packet artifact",
        )

    extra_scope = sorted(
        set(candidate_metadata.mutation_scope) - set(task_packet.allowed_mutation_surface)
    )
    if extra_scope:
        raise CandidateExecutionError(
            "semantic_drift",
            f"candidate metadata requests mutation scope outside task packet: {extra_scope}",
        )


def _validate_task_packet_hash(task_packet: CodingTaskPacket) -> None:
    payload = task_packet.model_dump(mode="json")
    expected_hash = payload["task_packet_hash"]
    payload["task_packet_hash"] = "pending"
    payload.pop("schema_version", None)
    if stable_hash(payload) != expected_hash:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "task packet artifact hash does not match its payload",
        )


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
    "TaskPacketProvenanceArtifact",
    "assert_candidate_does_not_reference_hidden_seeds",
    "assert_candidate_visible_text_has_no_hidden_seeds",
    "build_review_record",
    "load_task_packet_provenance_artifact",
    "review_gate_result",
    "run_discover_review",
    "validate_task_packet_provenance_artifact",
    "write_review_record",
]
