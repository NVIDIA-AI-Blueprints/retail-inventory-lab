"""Pre-simulation discovery review records.

Review artifacts are governance evidence only. They reject or accept candidate
code before simulator rollout, but they do not define transition, feasibility,
cost, reward, KPI, or final-ranking semantics.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pprint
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

from .artifacts import read_json_artifact, write_json_artifact
from .candidates import build_candidate_context, load_candidate_from_ref
from .constants import REQUIRED_REVIEW_AGENT_PROFILE
from .models import (
    CandidateImplementationProvenance,
    CandidateMetadata,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    FailureCategory,
    GateResult,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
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
            require_accepted_review=False,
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

    if metadata_payload is not None and candidate_metadata is not None:
        metadata_payload, candidate_metadata = _candidate_metadata_with_review_provenance(
            candidate=candidate,
            metadata=metadata_payload,
            candidate_metadata=candidate_metadata,
            candidate_id=candidate_id,
            task_packet_id=resolved_task_packet_id or "legacy_direct_evaluate",
            status=status,
            failure_category=failure_category,
            failure_reason=failure_reason,
        )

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
        "mechanism_review": _mechanism_review_checks(static_scan_result),
    }
    if failure_category is not None:
        results["failure"] = {
            "category": failure_category,
            "reason": failure_reason or "candidate failed review",
        }
    return results


def _mechanism_review_checks(static_scan_result: StaticScanResult) -> dict[str, Any]:
    messages = [finding.message.lower() for finding in static_scan_result.findings]

    def failed_by(*tokens: str) -> bool:
        return any(token in message for message in messages for token in tokens)

    checks = {
        "representation_metadata_match": not failed_by("representation metadata mismatch"),
        "neural_not_action_scale_probe": not failed_by(
            "action_scale_probe",
            "smoke implementation",
        ),
        "observation_value_use": not failed_by(
            "shape-only",
            "not only observation shape/device",
        ),
        "non_constant_behavior": not failed_by("constant-zero"),
        "feature_contract_matches_metadata": not failed_by("feature_contract"),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "status": "failed" if failed else "passed",
        "checks": {
            name: {"status": "passed" if passed else "failed"} for name, passed in checks.items()
        },
        "failed_checks": failed,
        "static_finding_count": len(static_scan_result.findings),
    }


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
    require_accepted_review: bool = True,
) -> TaskPacketProvenanceArtifact | None:
    """Load a referenced task packet from the evaluator run or candidate workbench."""
    if task_packet_id is None or task_packet_id == "legacy_direct_evaluate":
        return None

    searched_paths = _task_packet_candidate_paths(
        task_packet_id,
        run_dir=run_dir,
        candidate=candidate,
    )
    for path in searched_paths:
        if not path.exists():
            continue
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
        metadata = _literal_candidate_metadata(candidate)
        if _requires_candidate_harness_handoff(metadata):
            _validate_task_packet_candidate_harness_artifacts(
                task_packet,
                task_packet_path=path,
                run_dir=run_dir,
                candidate=candidate,
                require_accepted_review=require_accepted_review,
            )
        return TaskPacketProvenanceArtifact(task_packet=task_packet, path=path)
    searched = [str(path) for path in searched_paths]
    raise CandidateExecutionError(
        "unreproducible_artifact",
        "candidate metadata references a task packet but no task packet artifact was found: "
        f"{searched}",
    )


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
    if _requires_candidate_metadata_harness_handoff(candidate_metadata):
        _validate_implementation_provenance_hashes(task_packet, candidate_metadata)


def _requires_candidate_harness_handoff(metadata: dict[str, Any]) -> bool:
    return (
        metadata.get("implementation_mechanism") in {"agent_candidate", "opencode_candidate"}
        or metadata.get("implementation_provenance") is not None
    )


def _requires_candidate_metadata_harness_handoff(
    candidate_metadata: CandidateMetadata,
) -> bool:
    return (
        candidate_metadata.implementation_mechanism in {"agent_candidate", "opencode_candidate"}
        or candidate_metadata.implementation_provenance is not None
    )


def _validate_task_packet_candidate_harness_artifacts(
    task_packet: CodingTaskPacket,
    *,
    task_packet_path: Path,
    run_dir: Path,
    candidate: str,
    require_accepted_review: bool,
) -> None:
    metadata = _literal_candidate_metadata(candidate)
    provenance = _candidate_implementation_provenance(metadata)
    if metadata.get("implementation_mechanism") == "agent_candidate" and provenance is None:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "agent-candidate metadata is missing candidate_harness implementation_provenance",
        )
    root = _candidate_harness_artifact_root(
        task_packet.task_packet_id,
        task_packet_path=task_packet_path,
        run_dir=run_dir,
        candidate=candidate,
        metadata=metadata,
    )
    manifest_path, run_record_path, output_summary_path = _implementation_artifact_paths(
        root,
        task_packet=task_packet,
        metadata=metadata,
    )

    try:
        manifest = read_json_artifact(manifest_path, OpenCodeJobManifest)
        run_record = read_json_artifact(run_record_path, OpenCodeRunRecord)
        output_summary = read_json_artifact(
            output_summary_path,
            CandidateWorkspaceOutputSummary,
        )
    except Exception as exc:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"candidate harness implementation artifact is invalid: {type(exc).__name__}: {exc}",
        ) from exc

    if manifest.task_packet_id != task_packet.task_packet_id:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness job manifest task_packet_id does not match task packet",
        )
    if manifest.prompt_hash != task_packet.prompt_hash:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness job manifest prompt_hash does not match task packet",
        )
    if manifest.redaction_status != "passed" or not manifest.output_hashes:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness manifest must be finalized with passed redaction and output hashes",
        )
    if run_record.status != "succeeded" or run_record.redaction_status != "passed":
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness run record must be succeeded with passed redaction",
        )
    if run_record.task_packet_id != task_packet.task_packet_id:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness run record task_packet_id does not match task packet",
        )
    if output_summary.task_packet_id != task_packet.task_packet_id:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness output summary task_packet_id does not match task packet",
        )
    if output_summary.prompt_hash != task_packet.prompt_hash:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness output summary prompt_hash does not match task packet",
        )
    if manifest.output_hashes != output_summary.output_hashes:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate harness manifest output hashes do not match the accepted output summary",
        )
    candidate_path = Path(candidate)
    if candidate_path.exists():
        try:
            relative_candidate = candidate_path.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise CandidateExecutionError(
                "unreproducible_artifact",
                "candidate path is not under the implementation run directory",
            ) from exc
        expected_candidate = Path(task_packet.artifact_output_dir) / Path(
            output_summary.candidate_module_path
        )
        if relative_candidate.as_posix() != expected_candidate.as_posix():
            raise CandidateExecutionError(
                "unreproducible_artifact",
                "candidate path does not match the accepted candidate harness output summary",
            )
    missing_outputs = [
        path
        for path in output_summary.accepted_output_paths
        if not (root / task_packet.artifact_output_dir / path).exists()
    ]
    if missing_outputs:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "accepted candidate harness output(s) are missing from candidate artifact dir: "
            f"{missing_outputs}",
        )
    mismatched_hashes = [
        path
        for path in output_summary.accepted_output_paths
        if _sha256_file(root / task_packet.artifact_output_dir / path)
        != output_summary.output_hashes[path]
    ]
    if mismatched_hashes:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"accepted candidate harness output hash mismatch: {mismatched_hashes}",
        )
    if require_accepted_review:
        _validate_required_review_artifact(
            root=root,
            candidate=candidate,
            task_packet=task_packet,
        )


def _candidate_harness_artifact_root(
    task_packet_id: str,
    *,
    task_packet_path: Path,
    run_dir: Path,
    candidate: str,
    metadata: dict[str, Any],
) -> Path:
    roots = [run_dir, *_candidate_workbench_roots(Path(candidate)), task_packet_path.parents[1]]
    runtime_dirs = _candidate_harness_runtime_dirs(metadata)
    for root in _unique_paths(roots):
        if (root / "task_packets" / f"{task_packet_id}.json").exists() and any(
            (root / runtime_dir).exists() for runtime_dir in runtime_dirs
        ):
            return root
    raise CandidateExecutionError(
        "unreproducible_artifact",
        "candidate task packet has no matching candidate harness implementation artifacts",
    )


def _candidate_harness_runtime_dirs(metadata: dict[str, Any]) -> tuple[str, ...]:
    provenance = _candidate_implementation_provenance(metadata)
    if provenance is None:
        return (
            ("opencode",)
            if metadata.get("implementation_mechanism") == "opencode_candidate"
            else ("deep_agents",)
        )
    dirs = []
    for relative in (
        provenance.candidate_harness_manifest_path,
        provenance.candidate_harness_run_record_path,
        provenance.candidate_workspace_output_summary_path,
    ):
        if not relative:
            continue
        parts = Path(relative).parts
        if parts:
            dirs.append(parts[0])
    return tuple(sorted(set(dirs))) or ("opencode",)


def _implementation_artifact_paths(
    root: Path,
    *,
    task_packet: CodingTaskPacket,
    metadata: dict[str, Any],
) -> tuple[Path, Path, Path]:
    provenance = _candidate_implementation_provenance(metadata)
    if provenance is not None and (
        provenance.candidate_harness_manifest_path
        and provenance.candidate_harness_run_record_path
        and provenance.candidate_workspace_output_summary_path
    ):
        legacy_opencode_record = provenance.candidate_harness_run_record_path.startswith(
            "opencode/"
        )
        run_record_name = (
            "OpenCodeRunRecord" if legacy_opencode_record else "CandidateHarnessRunRecord"
        )
        manifest_name = (
            "OpenCodeJobManifest" if legacy_opencode_record else "CandidateHarnessManifest"
        )
        return (
            _required_relative_artifact_path(
                root,
                provenance.candidate_harness_manifest_path,
                manifest_name,
            ),
            _required_relative_artifact_path(
                root,
                provenance.candidate_harness_run_record_path,
                run_record_name,
            ),
            _required_relative_artifact_path(
                root,
                provenance.candidate_workspace_output_summary_path,
                "CandidateWorkspaceOutputSummary",
            ),
        )
    return (
        _required_legacy_opencode_artifact_path(
            root,
            "opencode/jobs",
            f"*{task_packet.task_packet_id}*.json",
            "OpenCodeJobManifest",
        ),
        _required_legacy_opencode_artifact_path(
            root,
            "opencode/runs",
            f"*{task_packet.task_packet_id}*_run.json",
            "OpenCodeRunRecord",
        ),
        _required_legacy_opencode_artifact_path(
            root,
            "opencode/runs",
            f"*{task_packet.task_packet_id}*_outputs.json",
            "CandidateWorkspaceOutputSummary",
        ),
    )


def _candidate_implementation_provenance(
    metadata: dict[str, Any],
) -> CandidateImplementationProvenance | None:
    provenance_payload = metadata.get("implementation_provenance")
    if not isinstance(provenance_payload, dict):
        return None
    try:
        return CandidateImplementationProvenance.model_validate(provenance_payload)
    except Exception as exc:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"candidate implementation provenance is invalid: {type(exc).__name__}: {exc}",
        ) from exc


def _required_relative_artifact_path(root: Path, relative: str, artifact_name: str) -> Path:
    path = root / relative
    if not path.exists():
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"expected exactly one {artifact_name} under {path.parent}, found 0",
        )
    return path


def _required_legacy_opencode_artifact_path(
    root: Path,
    relative_dir: str,
    pattern: str,
    artifact_name: str,
) -> Path:
    candidates = sorted((root / relative_dir).glob(pattern))
    if len(candidates) != 1:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"expected exactly one {artifact_name} under {root / relative_dir}, "
            f"found {len(candidates)}",
        )
    return candidates[0]


def _unique_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def _validate_implementation_provenance_hashes(
    task_packet: CodingTaskPacket,
    candidate_metadata: CandidateMetadata,
) -> None:
    provenance = candidate_metadata.implementation_provenance
    if provenance is None:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate-harness metadata is missing implementation_provenance",
        )
    if provenance.task_packet_hash != task_packet.task_packet_hash:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate implementation provenance task_packet_hash does not match task packet",
        )
    if provenance.prompt_hash != task_packet.prompt_hash:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "candidate implementation provenance prompt_hash does not match task packet",
        )
    for artifact_field in (
        "candidate_harness_manifest_path",
        "candidate_harness_run_record_path",
        "candidate_workspace_output_summary_path",
    ):
        if getattr(provenance, artifact_field) is None:
            raise CandidateExecutionError(
                "unreproducible_artifact",
                f"candidate implementation provenance missing {artifact_field}",
            )


def _validate_required_review_artifact(
    *,
    root: Path,
    candidate: str,
    task_packet: CodingTaskPacket,
) -> None:
    metadata = _literal_candidate_metadata(candidate)
    provenance_payload = metadata.get("implementation_provenance")
    if not isinstance(provenance_payload, dict):
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "planned candidate-harness metadata is missing implementation_provenance",
        )
    try:
        provenance = CandidateImplementationProvenance.model_validate(provenance_payload)
    except Exception as exc:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"candidate implementation provenance is invalid: {type(exc).__name__}: {exc}",
        ) from exc
    if provenance.review_status != "accepted":
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "planned candidate-harness candidate must have accepted deterministic review "
            "before evaluation",
        )
    if provenance.review_record_path is None:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "accepted candidate-harness metadata is missing review_record_path",
        )
    review_path = root / provenance.review_record_path
    try:
        review_record = read_json_artifact(review_path, ReviewRecord)
    except Exception as exc:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            f"review_record_path does not resolve to a valid ReviewRecord: {type(exc).__name__}",
        ) from exc
    if review_record.review_status != "accepted":
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "review_record_path must point to an accepted ReviewRecord",
        )
    if review_record.task_packet_id != task_packet.task_packet_id:
        raise CandidateExecutionError(
            "unreproducible_artifact",
            "ReviewRecord task_packet_id does not match task packet",
        )


def _literal_candidate_metadata(candidate: str) -> dict[str, Any]:
    path = Path(candidate)
    if not path.exists():
        return {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        raise CandidateExecutionError(
            "static_check_failed",
            f"candidate source is not parseable: {type(exc).__name__}: {exc}",
        ) from exc
    for node in getattr(tree, "body", []):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
            for target in node.targets
        ):
            continue
        try:
            value = ast.literal_eval(node.value)
        except Exception as exc:
            raise CandidateExecutionError(
                "static_check_failed",
                "CANDIDATE_METADATA must be a literal mapping for planned candidate-harness "
                "provenance",
            ) from exc
        if not isinstance(value, dict):
            raise CandidateExecutionError(
                "static_check_failed",
                "CANDIDATE_METADATA must be a mapping for planned candidate-harness provenance",
            )
        return value
    return {}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _candidate_metadata_with_review_provenance(
    *,
    candidate: str,
    metadata: dict[str, Any],
    candidate_metadata: CandidateMetadata,
    candidate_id: str,
    task_packet_id: str,
    status: ReviewRecordStatus,
    failure_category: FailureCategory | None,
    failure_reason: str | None,
) -> tuple[dict[str, Any], CandidateMetadata]:
    provenance = candidate_metadata.implementation_provenance
    if provenance is None:
        return metadata, candidate_metadata
    reason = (
        "accepted"
        if status == "accepted"
        else (
            _sanitized_failure_reason(failure_category, failure_reason)
            or "candidate failed deterministic review"
        )
    )
    review_id = _review_id(candidate_id, task_packet_id)
    updated_provenance = provenance.model_copy(
        update={
            "review_status": status,
            "accepted_rejected_reason": reason,
            "review_record_path": (Path("reviews") / f"{review_id}.json").as_posix(),
        }
    )
    updated_metadata = dict(metadata)
    updated_metadata["implementation_provenance"] = updated_provenance.model_dump(mode="json")
    _write_candidate_metadata_payload(candidate, updated_metadata)
    _refresh_review_metadata_output_hashes(
        candidate=candidate,
        task_packet_id=task_packet_id,
        metadata=updated_metadata,
    )
    return updated_metadata, CandidateMetadata.model_validate(updated_metadata)


def _write_candidate_metadata_payload(candidate: str, metadata: dict[str, Any]) -> None:
    path = Path(candidate)
    if not path.exists():
        return
    source = path.read_text(encoding="utf-8")
    assignment = f"CANDIDATE_METADATA = {pprint.pformat(metadata, sort_dicts=True)}\n"
    try:
        tree = ast.parse(source)
    except SyntaxError:
        path.write_text(f"{source.rstrip()}\n\n{assignment}", encoding="utf-8")
    else:
        lines = source.splitlines(keepends=True)
        for node in getattr(tree, "body", []):
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
                for target in node.targets
            ):
                continue
            lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)] = [assignment]
            path.write_text("".join(lines), encoding="utf-8")
            break
        else:
            path.write_text(f"{source.rstrip()}\n\n{assignment}", encoding="utf-8")

    metadata_path = path.with_name("candidate_metadata.json")
    if metadata_path.exists():
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _refresh_review_metadata_output_hashes(
    *,
    candidate: str,
    task_packet_id: str,
    metadata: dict[str, Any],
) -> None:
    """Refresh candidate harness output hashes after review annotates metadata."""
    if task_packet_id == "legacy_direct_evaluate" or not _requires_candidate_harness_handoff(
        metadata
    ):
        return
    root = _candidate_harness_root_for_review_refresh(Path(candidate), task_packet_id, metadata)
    if root is None:
        return
    try:
        task_packet = read_json_artifact(
            root / "task_packets" / f"{task_packet_id}.json",
            CodingTaskPacket,
        )
        manifest_path, run_record_path, output_summary_path = _implementation_artifact_paths(
            root,
            task_packet=task_packet,
            metadata=metadata,
        )
        manifest = read_json_artifact(manifest_path, OpenCodeJobManifest)
        run_record = read_json_artifact(run_record_path, OpenCodeRunRecord)
        output_summary = read_json_artifact(output_summary_path, CandidateWorkspaceOutputSummary)
    except Exception:
        return
    artifact_output_dir = Path(
        str(metadata.get("artifact_output_dir") or f"candidates/{task_packet_id}")
    )
    refreshed_hashes = {
        path: _sha256_file(root / artifact_output_dir / path)
        for path in output_summary.accepted_output_paths
        if (root / artifact_output_dir / path).exists()
    }
    if set(refreshed_hashes) != set(output_summary.accepted_output_paths):
        return
    output_summary = output_summary.model_copy(update={"output_hashes": refreshed_hashes})
    run_record = run_record.model_copy(
        update={"output_hashes": refreshed_hashes, "output_summary": output_summary}
    )
    manifest = manifest.model_copy(update={"output_hashes": refreshed_hashes})
    write_json_artifact(output_summary_path, output_summary)
    write_json_artifact(run_record_path, run_record)
    write_json_artifact(manifest_path, manifest)


def _candidate_harness_root_for_review_refresh(
    candidate_path: Path,
    task_packet_id: str,
    metadata: dict[str, Any],
) -> Path | None:
    runtime_dirs = _candidate_harness_runtime_dirs(metadata)
    for root in _unique_paths(_candidate_workbench_roots(candidate_path)):
        if (root / "task_packets" / f"{task_packet_id}.json").exists() and (
            any((root / runtime_dir).exists() for runtime_dir in runtime_dirs)
        ):
            return root
    return None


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
