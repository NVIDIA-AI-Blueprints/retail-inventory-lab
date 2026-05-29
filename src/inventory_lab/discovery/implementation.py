"""Candidate implementation orchestration.

This module coordinates existing discovery boundaries only. Deep Agents owns
candidate implementation; the existing review/evaluator paths retain authority
over candidate acceptance, rollout, scoring, baselines, and promotion evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inventory_lab.config.discovery import GateExecutionMode

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .candidate_workspace_contract import (
    evaluation_plan_requires_runtime_hot_path_contract,
    missing_candidate_workspace_prompt_contract_tokens,
)
from .credentials import (
    DEFAULT_MODEL_CREDENTIAL_ENV_FILE,
    model_credential_env_names_from_workflow,
    scoped_model_credentials_from_env_file,
)
from .deep_agents_candidate_harness import (
    DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG,
    CandidateHarnessResult,
    DeepAgentsCandidateHarnessConfig,
    run_deep_agents_candidate_harness,
)
from .deep_agents_graphs import load_deep_agents_workflow_config
from .deep_agents_runner import DeepAgentsCandidateRunner
from .evaluator import (
    load_discovery_config,
    load_seed_bundle,
    run_discover_evaluate,
    run_pre_handoff_static_validation,
)
from .models import CodingTaskPacket, PreHandoffValidationReport
from .review import DiscoveryReviewResult, run_discover_review


@dataclass(frozen=True)
class DiscoveryImplementCandidateResult:
    """Returned by ``discover-implement-candidate`` orchestration."""

    run_dir: Path
    task_packet: CodingTaskPacket
    task_packet_path: Path
    prompt_path: Path
    manifest_path: Path
    candidate_harness_result: CandidateHarnessResult
    candidate_path: Path | None
    pre_handoff_validation: PreHandoffValidationReport | None
    review_result: DiscoveryReviewResult | None
    evaluation_result: Any | None
    handoff_path: Path
    agent_result: Any | None = None


def run_discover_implement_candidate(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    task_packet: str | Path,
    gate_name: str | None = None,
    legacy_review_compatibility: bool = False,
    gate_execution_mode: GateExecutionMode | None = None,
    cascade: bool | None = None,
    agent_workflow_config: Path | None = None,
    deep_agents_runtime_config: DeepAgentsCandidateHarnessConfig | None = None,
    deep_agents_runner: DeepAgentsCandidateRunner | None = None,
    repo_root: Path | None = None,
) -> DiscoveryImplementCandidateResult:
    """Implement one task packet through a candidate harness, review, and evaluation."""
    discovery_config = load_discovery_config(discovery_config_path)
    hidden_seed_ids = load_seed_bundle(discovery_config.seeds.promotion).seed_ids
    resolved_run_dir = run_dir.resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    resolved_task_packet_path = _resolve_task_packet_path(resolved_run_dir, task_packet)
    task_packet_model = read_json_artifact(resolved_task_packet_path, CodingTaskPacket)
    prompt_path = _resolve_prompt_path(resolved_run_dir, task_packet_model)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    _validate_prompt_artifact_contract(prompt_text, prompt_path, task_packet_model)

    workflow_config_path = agent_workflow_config or DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG
    runtime_config = deep_agents_runtime_config or DeepAgentsCandidateHarnessConfig(
        workflow_config_path=workflow_config_path
    )
    manifest_path = (
        resolved_run_dir
        / "deep_agents"
        / "jobs"
        / f"deep_agents_job_{task_packet_model.task_packet_id}.json"
    )
    candidate_workflow = load_deep_agents_workflow_config(runtime_config.workflow_config_path)
    with scoped_model_credentials_from_env_file(
        model_credential_env_names_from_workflow(candidate_workflow),
        env_file=DEFAULT_MODEL_CREDENTIAL_ENV_FILE,
    ):
        candidate_harness_result = run_deep_agents_candidate_harness(
            task_packet=task_packet_model,
            prompt_text=prompt_text,
            hidden_seed_ids=hidden_seed_ids,
            run_dir=resolved_run_dir,
            repo_root=repo_root,
            runtime_config=runtime_config,
            runner=deep_agents_runner,
            manifest_path=manifest_path,
        )

    candidate_path = _accepted_candidate_path(candidate_harness_result)
    pre_handoff_validation: PreHandoffValidationReport | None = None
    review_result: DiscoveryReviewResult | None = None
    evaluation_result: Any | None = None
    review_command = _review_command(
        discovery_config_path,
        run_dir=resolved_run_dir,
        candidate_path=candidate_path,
        gate_name=gate_name,
        task_packet_id=task_packet_model.task_packet_id,
    )
    evaluation_command = _evaluation_command(
        discovery_config_path,
        run_dir=resolved_run_dir,
        candidate_path=candidate_path,
        gate_name=gate_name,
        legacy_review_compatibility=legacy_review_compatibility,
        gate_execution_mode=gate_execution_mode,
        cascade=cascade,
    )
    evaluation_skipped_reason: str | None = None

    if candidate_harness_result.run_record.status == "succeeded" and candidate_path is not None:
        pre_handoff_validation = run_pre_handoff_static_validation(
            discovery_config_path,
            candidate=candidate_path,
            output=resolved_run_dir,
            gate_name=gate_name,
            report_artifact_id=(
                Path("implementation")
                / f"pre_handoff_validation_{task_packet_model.task_packet_id}.json"
            ),
        )
        if pre_handoff_validation.status == "passed":
            review_result = run_discover_review(
                discovery_config_path,
                candidate=str(candidate_path),
                output=resolved_run_dir,
                gate_name=gate_name,
                task_packet_id=task_packet_model.task_packet_id,
            )
            if (
                review_result.review_record.review_status == "accepted"
                or legacy_review_compatibility
            ):
                evaluation_result = run_discover_evaluate(
                    discovery_config_path,
                    candidate=str(candidate_path),
                    output=resolved_run_dir,
                    gate_name=gate_name,
                    legacy_review_compatibility=legacy_review_compatibility,
                    gate_execution_mode=gate_execution_mode,
                    cascade=cascade,
                )
            else:
                evaluation_skipped_reason = "review_status_not_accepted"
        else:
            evaluation_skipped_reason = "pre_handoff_validation_failed"
    else:
        evaluation_skipped_reason = _harness_not_succeeded_reason(candidate_harness_result)

    handoff_path = _write_handoff_artifact(
        resolved_run_dir,
        discovery_config_path=discovery_config_path,
        task_packet=task_packet_model,
        task_packet_path=resolved_task_packet_path,
        prompt_path=prompt_path,
        manifest_path=manifest_path,
        candidate_harness_result=candidate_harness_result,
        candidate_path=candidate_path,
        pre_handoff_validation=pre_handoff_validation,
        review_result=review_result,
        evaluation_result=evaluation_result,
        review_command=review_command,
        evaluation_command=evaluation_command,
        evaluation_skipped_reason=evaluation_skipped_reason,
        hidden_seed_ids=hidden_seed_ids,
    )

    return DiscoveryImplementCandidateResult(
        run_dir=resolved_run_dir,
        task_packet=task_packet_model,
        task_packet_path=resolved_task_packet_path,
        prompt_path=prompt_path,
        manifest_path=manifest_path,
        candidate_harness_result=candidate_harness_result,
        candidate_path=candidate_path,
        pre_handoff_validation=pre_handoff_validation,
        review_result=review_result,
        evaluation_result=evaluation_result,
        handoff_path=handoff_path,
    )


def _harness_not_succeeded_reason(result: CandidateHarnessResult) -> str:
    return "candidate_harness_not_succeeded"


def _resolve_task_packet_path(run_dir: Path, task_packet: str | Path) -> Path:
    raw = Path(task_packet)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                run_dir / raw,
                run_dir / "task_packets" / raw,
                run_dir / "task_packets" / f"{raw}.json",
            ]
        )
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            resolved = candidate.resolve()
            try:
                resolved.relative_to(run_dir)
            except ValueError as exc:
                raise ValueError("task packet path must live under run_dir") from exc
            return resolved
    raise FileNotFoundError(f"task packet not found under {run_dir}: {task_packet}")


def _resolve_prompt_path(run_dir: Path, task_packet: CodingTaskPacket) -> Path:
    prompt_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
    if not prompt_path.exists():
        raise FileNotFoundError(f"prompt artifact not found for task packet: {prompt_path}")
    return prompt_path.resolve()


def _validate_prompt_artifact_contract(
    prompt_text: str,
    prompt_path: Path,
    task_packet: CodingTaskPacket,
) -> None:
    missing = missing_candidate_workspace_prompt_contract_tokens(
        prompt_text,
        require_runtime_hot_path=evaluation_plan_requires_runtime_hot_path_contract(
            task_packet.evaluation_plan
        ),
    )
    if missing:
        raise ValueError(
            "Candidate workspace prompt artifact missing required implementation "
            f"contract token(s) before candidate implementation launch: {prompt_path}: {missing}"
        )


def _accepted_candidate_path(result: CandidateHarnessResult) -> Path | None:
    if result.accepted_artifact_dir is None or result.output_summary is None:
        return None
    return result.accepted_artifact_dir / result.output_summary.candidate_module_path


def _review_command(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    candidate_path: Path | None,
    gate_name: str | None,
    task_packet_id: str,
) -> list[str] | None:
    if candidate_path is None:
        return None
    command = [
        "inventory-lab",
        "discover-review",
        str(discovery_config_path),
        "--candidate",
        str(candidate_path),
        "--output",
        str(run_dir),
        "--task-packet-id",
        task_packet_id,
    ]
    if gate_name is not None:
        command.extend(["--gate", gate_name])
    return command


def _evaluation_command(
    discovery_config_path: Path,
    *,
    run_dir: Path,
    candidate_path: Path | None,
    gate_name: str | None,
    legacy_review_compatibility: bool,
    gate_execution_mode: GateExecutionMode | None,
    cascade: bool | None,
) -> list[str] | None:
    if candidate_path is None:
        return None
    command = [
        "inventory-lab",
        "discover-evaluate",
        str(discovery_config_path),
        "--candidate",
        str(candidate_path),
        "--output",
        str(run_dir),
    ]
    if gate_name is not None:
        command.extend(["--gate", gate_name])
    if legacy_review_compatibility:
        command.append("--legacy-review-compatibility")
    if gate_execution_mode == "single_gate" or (gate_execution_mode is None and cascade is False):
        command.append("--single-gate")
    return command


def _write_handoff_artifact(
    run_dir: Path,
    *,
    discovery_config_path: Path,
    task_packet: CodingTaskPacket,
    task_packet_path: Path,
    prompt_path: Path,
    manifest_path: Path,
    candidate_harness_result: CandidateHarnessResult,
    candidate_path: Path | None,
    pre_handoff_validation: PreHandoffValidationReport | None,
    review_result: DiscoveryReviewResult | None,
    evaluation_result: Any | None,
    review_command: list[str] | None,
    evaluation_command: list[str] | None,
    evaluation_skipped_reason: str | None,
    hidden_seed_ids: list[int],
) -> Path:
    store = DiscoveryArtifactStore(run_dir)
    runtime = candidate_harness_result.run_record.candidate_harness_runtime
    candidate_harness_payload = {
        "runtime": runtime,
        "agent_runtime": candidate_harness_result.run_record.agent_runtime,
        "coding_agent_profile": candidate_harness_result.run_record.coding_agent_profile,
        "graph_id": candidate_harness_result.run_record.graph_id,
        "thread_id": candidate_harness_result.run_record.thread_id,
        "run_id": candidate_harness_result.run_record.run_id,
        "backend_routes_hash": candidate_harness_result.run_record.backend_routes_hash,
        "permission_profile_hash": candidate_harness_result.run_record.permission_profile_hash,
        "virtual_workspace": candidate_harness_result.run_record.virtual_workspace,
        "filesystem_tool_access": candidate_harness_result.run_record.filesystem_tool_access,
        "manifest_path": str(manifest_path),
        "run_record_path": (
            None
            if candidate_harness_result.run_record_path is None
            else str(candidate_harness_result.run_record_path)
        ),
        "output_summary_path": (
            None
            if candidate_harness_result.output_summary_path is None
            else str(candidate_harness_result.output_summary_path)
        ),
        "candidate_artifact_dir": (
            None
            if candidate_harness_result.accepted_artifact_dir is None
            else str(candidate_harness_result.accepted_artifact_dir)
        ),
        "status": candidate_harness_result.run_record.status,
        "failure_category": candidate_harness_result.run_record.failure_category,
        "failure_reason": candidate_harness_result.run_record.failure_reason,
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "implementation_id": f"implement_{task_packet.task_packet_id}",
        "created_at": datetime.now(UTC).isoformat(),
        "discovery_config_path": str(discovery_config_path),
        "run_dir": str(run_dir),
        "task_packet_id": task_packet.task_packet_id,
        "task_packet_path": str(task_packet_path),
        "prompt_path": str(prompt_path),
        "candidate_harness": candidate_harness_payload,
        "pre_handoff_validation": _pre_handoff_payload(pre_handoff_validation),
        "review": _review_payload(review_result, review_command),
        "evaluation": _evaluation_payload(
            evaluation_result,
            evaluation_command,
            evaluation_skipped_reason,
        ),
        "candidate_path": None if candidate_path is None else str(candidate_path),
        "authority": {
            "simulator_rollout": "discover-evaluate",
            "baseline_comparison": "discover-evaluate",
            "scoring": "discover-evaluate",
            "promotion": "human_gated",
        },
    }
    return store.write_json(
        Path("implementation") / f"implement_{task_packet.task_packet_id}.json",
        payload,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _pre_handoff_payload(
    report: PreHandoffValidationReport | None,
) -> dict[str, Any]:
    if report is None:
        return {
            "status": "skipped",
            "path": None,
            "failure_category": None,
            "failure_reason": None,
        }
    return {
        "status": report.status,
        "path": report.report_artifact_id,
        "candidate_source_path": report.candidate_source_path,
        "owning_contract": report.owning_contract,
        "gate_name": report.gate_name,
        "gate_kind": report.gate_kind,
        "failure_category": report.failure_category,
        "failure_reason": report.failure_reason,
        "runtime_gates_launched": report.runtime_gates_launched,
        "ranking_gates_launched": report.ranking_gates_launched,
        "ts2_or_promotion_gates_launched": report.ts2_or_promotion_gates_launched,
    }


def _review_payload(
    review_result: DiscoveryReviewResult | None,
    command: list[str] | None,
) -> dict[str, Any]:
    if review_result is None:
        return {
            "command": command,
            "status": "skipped",
            "review_path": None,
            "failure_categories": [],
        }
    return {
        "command": command,
        "status": review_result.review_record.review_status,
        "review_path": str(review_result.review_path),
        "failure_categories": list(review_result.review_record.failure_categories),
    }


def _evaluation_payload(
    evaluation_result: Any | None,
    command: list[str] | None,
    skipped_reason: str | None,
) -> dict[str, Any]:
    if evaluation_result is None:
        return {
            "command": command,
            "status": "skipped",
            "score_path": None,
            "candidate_record_path": None,
            "failure_category": None,
            "failure_reason": skipped_reason,
        }
    return {
        "command": command,
        "status": evaluation_result.score.status,
        "score_path": str(evaluation_result.score_path),
        "candidate_record_path": str(evaluation_result.candidate_record_path),
        "failure_category": evaluation_result.score.failure_category,
        "failure_reason": evaluation_result.score.failure_reason,
    }


__all__ = [
    "DiscoveryImplementCandidateResult",
    "run_discover_implement_candidate",
]
