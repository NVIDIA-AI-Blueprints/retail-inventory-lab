"""Live OpenCode smoke helper for the candidate harness path.

This module builds a minimal candidate implementation job and runs the real
OpenCode subprocess through the repo harness. It proves that the implementation
path can produce fresh candidate source; it does not run simulator rollouts or
change evaluator authority.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .artifacts import write_json_artifact
from .constants import OPENCODE_REQUIRED_CODING_PROFILE
from .evaluator import load_discovery_config, load_seed_bundle
from .implementation import (
    DiscoveryImplementCandidateResult,
    run_discover_implement_candidate,
)
from .models import CodingTaskPacket, OpenCodeJobManifest
from .nat_runner import nat_package_available
from .opencode_harness import (
    OpenCodeHarnessConfig,
    OpenCodeHarnessResult,
    opencode_command_template_hash,
    run_opencode_harness,
)
from .prompts import prompt_contract_refs, stable_hash

_LIVE_TASK_PACKET_ID = "live_opencode_smoke"
_LIVE_PROMPT_ID = "live_opencode_smoke_prompt"
_GENERATION_MARKER = "CANDIDATE_GENERATED_BY_OPENCODE"
_HELLO_WORLD_TASK_PACKET_ID = "live_opencode_hello_world_smoke"
_HELLO_WORLD_PROMPT_ID = "live_opencode_hello_world_smoke_prompt"
_HELLO_WORLD_PROGRAM_PATH = "hello-world.py"
_HELLO_WORLD_MARKER = "HELLO_WORLD_GENERATED_BY_OPENCODE"
_RUNTIME_HOT_PATH_PROMPT_CONTRACT = (
    "Runtime hot-path contract: `runtime_gpu_hot_path` uses the validated "
    "DiscoveryConfig.runtime_gpu_hot_path.budget with `max_act_time_ratio`, "
    "`act_timing_warmup`, `act_timing_repeats`, and `runtime_sync_policy`. CUDA "
    "evidence uses `cuda_event`; CPU timing records `cpu_runtime_diagnostic` only. "
    "Promotion-grade claims require `gpu_synchronization_evidence=true`; CPU timing "
    "is diagnostic only."
)


@dataclass(frozen=True)
class LiveOpenCodeSmokeResult:
    """Result payload for a live OpenCode smoke run."""

    status_path: Path
    harness_result: OpenCodeHarnessResult
    candidate_path: Path
    generated_code_hash: str
    nat_runtime_available: bool


@dataclass(frozen=True)
class LiveOpenCodeHelloWorldSmokeResult:
    """Result payload for a live OpenCode hello-world smoke run."""

    status_path: Path
    harness_result: OpenCodeHarnessResult
    workspace_program_path: Path
    accepted_program_path: Path
    generated_code_hash: str
    nat_runtime_available: bool


@dataclass(frozen=True)
class LiveNatOpenCodeSmokeResult:
    """Result payload for a live NAT CLI plus OpenCode smoke run."""

    status_path: Path
    implementation_result: DiscoveryImplementCandidateResult
    candidate_path: Path
    generated_code_hash: str


def run_live_opencode_smoke(
    *,
    run_dir: Path,
    repo_root: Path,
    discovery_config_path: Path = Path("configs/discovery/baseline.yaml"),
    env_file: Path = Path(".env"),
    opencode_executable: str = "opencode",
    timeout_sec: int = 180,
) -> LiveOpenCodeSmokeResult:
    """Run a live OpenCode candidate-generation smoke through the harness."""
    resolved_executable = shutil.which(opencode_executable)
    if resolved_executable is None:
        raise RuntimeError(f"OpenCode executable is unavailable: {opencode_executable}")

    resolved_run_dir = run_dir.resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    runtime_config = OpenCodeHarnessConfig(
        opencode_executable=resolved_executable,
        opencode_home=resolved_run_dir / "opencode_home",
    )
    created_at = datetime.now(UTC).isoformat()
    prompt_text = _live_prompt()
    prompt_hash = _sha256_text(prompt_text)
    task_packet = _live_task_packet(created_at=created_at, prompt_hash=prompt_hash)
    manifest = _live_manifest(
        run_dir=resolved_run_dir,
        task_packet=task_packet,
        created_at=created_at,
        runtime_config=runtime_config,
        timeout_sec=timeout_sec,
    )
    hidden_seed_ids = _hidden_seed_ids(discovery_config_path)
    manifest_path = resolved_run_dir / "opencode" / "jobs" / f"{manifest.manifest_id}.json"
    write_json_artifact(
        manifest_path,
        manifest,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )

    with _scoped_credential_from_env_file(env_file, "inf_key"):
        harness_result = run_opencode_harness(
            manifest=manifest,
            task_packet=task_packet,
            prompt_text=prompt_text,
            hidden_seed_ids=hidden_seed_ids,
            repo_root=repo_root,
            runtime_config=runtime_config,
            manifest_path=manifest_path,
        )
    if harness_result.run_record.status != "succeeded":
        raise RuntimeError(
            "live OpenCode smoke did not produce accepted candidate outputs: "
            f"{harness_result.run_record.failure_category}: "
            f"{harness_result.run_record.failure_reason}"
        )
    if harness_result.accepted_artifact_dir is None or harness_result.output_summary is None:
        raise RuntimeError("live OpenCode smoke succeeded without accepted artifacts")
    candidate_path = (
        harness_result.accepted_artifact_dir / harness_result.output_summary.candidate_module_path
    )
    candidate_source = candidate_path.read_text(encoding="utf-8")
    if _GENERATION_MARKER not in candidate_source:
        raise RuntimeError("live OpenCode candidate source is missing generation marker")

    generated_code_hash = _sha256_text(candidate_source)
    status_payload = {
        "schema_version": 1,
        "status": "succeeded",
        "created_at": datetime.now(UTC).isoformat(),
        "task_packet_id": task_packet.task_packet_id,
        "coding_agent_profile": OPENCODE_REQUIRED_CODING_PROFILE,
        "opencode_executable": resolved_executable,
        "manifest_path": str(manifest_path),
        "run_record_path": str(harness_result.run_record_path),
        "output_summary_path": str(harness_result.output_summary_path),
        "candidate_path": str(candidate_path),
        "generated_code_hash": generated_code_hash,
        "generated_code_marker": _GENERATION_MARKER,
        "nat_runtime_available": nat_package_available(),
        "simulator_evidence": "not_run_live_opencode_smoke_only",
    }
    status_path = write_json_artifact(
        resolved_run_dir / "opencode" / "live_smoke_status.json",
        status_payload,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return LiveOpenCodeSmokeResult(
        status_path=status_path,
        harness_result=harness_result,
        candidate_path=candidate_path,
        generated_code_hash=generated_code_hash,
        nat_runtime_available=nat_package_available(),
    )


def run_live_opencode_hello_world_smoke(
    *,
    run_dir: Path,
    repo_root: Path,
    discovery_config_path: Path = Path("configs/discovery/baseline.yaml"),
    env_file: Path = Path(".env"),
    opencode_executable: str = "opencode",
    timeout_sec: int = 180,
) -> LiveOpenCodeHelloWorldSmokeResult:
    """Run a live OpenCode smoke that writes ``hello-world.py`` at workspace root."""
    resolved_executable = shutil.which(opencode_executable)
    if resolved_executable is None:
        raise RuntimeError(f"OpenCode executable is unavailable: {opencode_executable}")

    resolved_run_dir = run_dir.resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    runtime_config = OpenCodeHarnessConfig(
        opencode_executable=resolved_executable,
        opencode_home=resolved_run_dir / "opencode_home",
    )
    created_at = datetime.now(UTC).isoformat()
    prompt_text = _hello_world_prompt()
    prompt_hash = _sha256_text(prompt_text)
    task_packet = _hello_world_task_packet(created_at=created_at, prompt_hash=prompt_hash)
    manifest = _hello_world_manifest(
        run_dir=resolved_run_dir,
        task_packet=task_packet,
        created_at=created_at,
        runtime_config=runtime_config,
        timeout_sec=timeout_sec,
    )
    hidden_seed_ids = _hidden_seed_ids(discovery_config_path)
    manifest_path = resolved_run_dir / "opencode" / "jobs" / f"{manifest.manifest_id}.json"
    write_json_artifact(
        manifest_path,
        manifest,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )

    with _scoped_credential_from_env_file(env_file, "inf_key"):
        harness_result = run_opencode_harness(
            manifest=manifest,
            task_packet=task_packet,
            prompt_text=prompt_text,
            hidden_seed_ids=hidden_seed_ids,
            repo_root=repo_root,
            runtime_config=runtime_config,
            manifest_path=manifest_path,
        )
    if harness_result.run_record.status != "succeeded":
        raise RuntimeError(
            "live OpenCode hello-world smoke did not produce accepted outputs: "
            f"{harness_result.run_record.failure_category}: "
            f"{harness_result.run_record.failure_reason}"
        )
    if harness_result.accepted_artifact_dir is None or harness_result.output_summary is None:
        raise RuntimeError("live OpenCode hello-world smoke succeeded without accepted artifacts")

    workspace_program_path = (
        Path(harness_result.manifest.workspace_path) / _HELLO_WORLD_PROGRAM_PATH
    )
    accepted_program_path = harness_result.accepted_artifact_dir / _HELLO_WORLD_PROGRAM_PATH
    program_source = workspace_program_path.read_text(encoding="utf-8")
    if _HELLO_WORLD_MARKER not in program_source:
        raise RuntimeError("live OpenCode hello-world program is missing generation marker")

    generated_code_hash = _sha256_text(program_source)
    status_payload = {
        "schema_version": 1,
        "status": "succeeded",
        "created_at": datetime.now(UTC).isoformat(),
        "task_packet_id": task_packet.task_packet_id,
        "coding_agent_profile": OPENCODE_REQUIRED_CODING_PROFILE,
        "opencode_executable": resolved_executable,
        "manifest_path": str(manifest_path),
        "run_record_path": str(harness_result.run_record_path),
        "output_summary_path": str(harness_result.output_summary_path),
        "workspace_program_path": str(workspace_program_path),
        "accepted_program_path": str(accepted_program_path),
        "generated_code_hash": generated_code_hash,
        "generated_code_marker": _HELLO_WORLD_MARKER,
        "nat_runtime_available": nat_package_available(),
        "simulator_evidence": "not_run_live_opencode_hello_world_smoke_only",
    }
    status_path = write_json_artifact(
        resolved_run_dir / "opencode" / "live_hello_world_smoke_status.json",
        status_payload,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return LiveOpenCodeHelloWorldSmokeResult(
        status_path=status_path,
        harness_result=harness_result,
        workspace_program_path=workspace_program_path,
        accepted_program_path=accepted_program_path,
        generated_code_hash=generated_code_hash,
        nat_runtime_available=nat_package_available(),
    )


def run_live_nat_opencode_smoke(
    *,
    run_dir: Path,
    repo_root: Path,
    discovery_config_path: Path = Path("configs/discovery/baseline.yaml"),
    env_file: Path = Path(".env"),
    timeout_sec: int = 300,
) -> LiveNatOpenCodeSmokeResult:
    """Run live NAT CLI manifest creation followed by live OpenCode generation."""
    resolved_run_dir = run_dir.resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    task_packet = prepare_live_opencode_task_artifacts(
        run_dir=resolved_run_dir,
        discovery_config_path=discovery_config_path,
    )
    with _scoped_credential_from_env_file(env_file, "inf_key"):
        implementation_result = run_discover_implement_candidate(
            discovery_config_path,
            run_dir=resolved_run_dir,
            task_packet=task_packet.task_packet_id,
            gate_name="static_scan",
            cascade=False,
            opencode_runtime_config=OpenCodeHarnessConfig(
                opencode_home=resolved_run_dir / "opencode_home"
            ),
            repo_root=repo_root,
        )
    if implementation_result.opencode_result.run_record.status != "succeeded":
        raise RuntimeError(
            "live NAT/OpenCode smoke did not produce accepted candidate outputs: "
            f"{implementation_result.opencode_result.run_record.failure_category}: "
            f"{implementation_result.opencode_result.run_record.failure_reason}"
        )
    if implementation_result.review_result is None:
        raise RuntimeError("live NAT/OpenCode smoke did not run review")
    if implementation_result.review_result.review_record.review_status != "accepted":
        raise RuntimeError(
            "live NAT/OpenCode smoke review did not accept generated candidate: "
            f"{implementation_result.review_result.review_record.review_status}"
        )
    if implementation_result.evaluation_result is None:
        raise RuntimeError("live NAT/OpenCode smoke did not run static evaluation")
    if implementation_result.evaluation_result.score.status != "passed":
        raise RuntimeError(
            "live NAT/OpenCode smoke static evaluation did not pass: "
            f"{implementation_result.evaluation_result.score.failure_category}: "
            f"{implementation_result.evaluation_result.score.failure_reason}"
        )
    if implementation_result.candidate_path is None:
        raise RuntimeError("live NAT/OpenCode smoke succeeded without candidate path")
    candidate_source = implementation_result.candidate_path.read_text(encoding="utf-8")
    if _GENERATION_MARKER not in candidate_source:
        raise RuntimeError("live NAT/OpenCode candidate source is missing generation marker")

    generated_code_hash = _sha256_text(candidate_source)
    status_payload = {
        "schema_version": 1,
        "status": "succeeded",
        "created_at": datetime.now(UTC).isoformat(),
        "task_packet_id": task_packet.task_packet_id,
        "coding_agent_profile": OPENCODE_REQUIRED_CODING_PROFILE,
        "nat_workflow_config_path": str(implementation_result.nat_result.workflow_config_path),
        "nat_trace_path": str(implementation_result.nat_result.trace_path),
        "manifest_path": str(implementation_result.manifest_path),
        "run_record_path": str(implementation_result.opencode_result.run_record_path),
        "output_summary_path": str(implementation_result.opencode_result.output_summary_path),
        "candidate_path": str(implementation_result.candidate_path),
        "handoff_path": str(implementation_result.handoff_path),
        "generated_code_hash": generated_code_hash,
        "generated_code_marker": _GENERATION_MARKER,
        "review_status": implementation_result.review_result.review_record.review_status,
        "evaluation_status": implementation_result.evaluation_result.score.status,
        "simulator_evidence": "static_scan_only_no_rollout",
    }
    status_path = write_json_artifact(
        resolved_run_dir / "opencode" / "live_nat_opencode_smoke_status.json",
        status_payload,
        hidden_seed_ids=_hidden_seed_ids(discovery_config_path),
        scan_for_seed_leaks=True,
    )
    return LiveNatOpenCodeSmokeResult(
        status_path=status_path,
        implementation_result=implementation_result,
        candidate_path=implementation_result.candidate_path,
        generated_code_hash=generated_code_hash,
    )


def prepare_live_opencode_task_artifacts(
    *,
    run_dir: Path,
    discovery_config_path: Path = Path("configs/discovery/baseline.yaml"),
) -> CodingTaskPacket:
    """Write the task packet and prompt artifacts consumed by live smoke runs."""
    created_at = datetime.now(UTC).isoformat()
    prompt_text = _live_prompt()
    prompt_hash = _sha256_text(prompt_text)
    task_packet = _live_task_packet(created_at=created_at, prompt_hash=prompt_hash)
    hidden_seed_ids = _hidden_seed_ids(discovery_config_path)
    write_json_artifact(
        run_dir / "task_packets" / f"{task_packet.task_packet_id}.json",
        task_packet,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    prompt_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt_text, encoding="utf-8")
    write_json_artifact(
        run_dir / "prompts" / f"{task_packet.prompt_id}.json",
        {
            "schema_version": 1,
            "prompt_id": task_packet.prompt_id,
            "task_packet_id": task_packet.task_packet_id,
            "prompt_hash": prompt_hash,
            "path": str(prompt_path),
        },
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )
    return task_packet


def _live_task_packet(*, created_at: str, prompt_hash: str) -> CodingTaskPacket:
    metadata = _live_candidate_metadata()
    candidate_api = {"action_shape": "(B, |F|)"}
    evaluation_plan = {"gate": "static_scan"}
    governance = {
        "no_simulator_semantic_changes": True,
        "hidden_promotion_seeds_redacted": True,
    }
    context_pack_ref, context_pack_budget_report = _smoke_context_pack_ref(
        task_packet_id=_LIVE_TASK_PACKET_ID,
        prompt_hash=prompt_hash,
        metadata_hash=_sha256_json(metadata),
        idea_ids=["live_opencode_smoke_idea"],
    )
    task_packet_payload = {
        "task_packet_id": _LIVE_TASK_PACKET_ID,
        "created_at": created_at,
        "prompt_id": _LIVE_PROMPT_ID,
        "idea_ids": ["live_opencode_smoke_idea"],
        "selector_decision_id": "live_opencode_smoke_selector",
        "baseline_pack_id": "live_opencode_smoke_baseline_pack",
        "allowed_mutation_surface": ["candidate_policy"],
        "candidate_api_contract": candidate_api,
        "candidate_metadata_template": metadata,
        "expected_outputs": {
            "candidate_file": "candidate.py",
            "candidate_metadata_file": "candidate_metadata.json",
        },
        "artifact_output_dir": "candidates/live_opencode_smoke",
        "review_gate_requirements": {"static_scan": True},
        "evaluation_plan": evaluation_plan,
        "governance_constraints": governance,
        "task_packet_hash": "pending",
        "prompt_hash": prompt_hash,
        "input_artifact_hashes": {
            "candidate_metadata_template.json": _sha256_json(metadata),
            "context/context_pack.json": context_pack_ref["context_pack_hash"],
            "prompt.md": prompt_hash,
        },
        "context_pack_ref": context_pack_ref,
        "context_pack_budget_report": context_pack_budget_report,
        "contract_refs": prompt_contract_refs(
            candidate_api=candidate_api,
            governance=governance,
            evaluation=evaluation_plan,
        ),
        "budget_report": {},
        "human_approval_id": None,
        "coding_agent_profile": OPENCODE_REQUIRED_CODING_PROFILE,
        "repair_context": None,
        "ablation_plan_id": None,
        "combination_parent_ids": [],
    }
    return _finalize_smoke_task_packet(task_packet_payload)


def _hello_world_task_packet(*, created_at: str, prompt_hash: str) -> CodingTaskPacket:
    metadata = _hello_world_candidate_metadata()
    candidate_api = {
        "program_path": _HELLO_WORLD_PROGRAM_PATH,
        "action_shape": "(B, |F|)",
    }
    evaluation_plan = {"gate": "static_scan"}
    governance = {
        "no_simulator_semantic_changes": True,
        "hidden_promotion_seeds_redacted": True,
    }
    context_pack_ref, context_pack_budget_report = _smoke_context_pack_ref(
        task_packet_id=_HELLO_WORLD_TASK_PACKET_ID,
        prompt_hash=prompt_hash,
        metadata_hash=_sha256_json(metadata),
        idea_ids=["live_opencode_hello_world_smoke_idea"],
    )
    task_packet_payload = {
        "task_packet_id": _HELLO_WORLD_TASK_PACKET_ID,
        "created_at": created_at,
        "prompt_id": _HELLO_WORLD_PROMPT_ID,
        "idea_ids": ["live_opencode_hello_world_smoke_idea"],
        "selector_decision_id": "live_opencode_hello_world_smoke_selector",
        "baseline_pack_id": "live_opencode_hello_world_smoke_baseline_pack",
        "allowed_mutation_surface": ["candidate_policy", "smoke_program"],
        "candidate_api_contract": candidate_api,
        "candidate_metadata_template": metadata,
        "expected_outputs": {
            "program_file": _HELLO_WORLD_PROGRAM_PATH,
            "candidate_metadata_file": "candidate_metadata.json",
        },
        "artifact_output_dir": "candidates/live_opencode_hello_world_smoke",
        "review_gate_requirements": {"static_scan": True},
        "evaluation_plan": evaluation_plan,
        "governance_constraints": governance,
        "task_packet_hash": "pending",
        "prompt_hash": prompt_hash,
        "input_artifact_hashes": {
            "candidate_metadata_template.json": _sha256_json(metadata),
            "context/context_pack.json": context_pack_ref["context_pack_hash"],
            "prompt.md": prompt_hash,
        },
        "context_pack_ref": context_pack_ref,
        "context_pack_budget_report": context_pack_budget_report,
        "contract_refs": prompt_contract_refs(
            candidate_api=candidate_api,
            governance=governance,
            evaluation=evaluation_plan,
        ),
        "budget_report": {},
        "human_approval_id": None,
        "coding_agent_profile": OPENCODE_REQUIRED_CODING_PROFILE,
        "repair_context": None,
        "ablation_plan_id": None,
        "combination_parent_ids": [],
    }
    return _finalize_smoke_task_packet(task_packet_payload)


def _smoke_context_pack_ref(
    *,
    task_packet_id: str,
    prompt_hash: str,
    metadata_hash: str,
    idea_ids: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    context_basis = {
        "schema_version": 1,
        "context_pack_id": f"context_pack_{task_packet_id}",
        "purpose": "live_opencode_smoke_minimal_context",
        "task_packet_id": task_packet_id,
        "prompt_hash": prompt_hash,
        "candidate_metadata_template_hash": metadata_hash,
        "selected_idea_ids": idea_ids,
    }
    context_hash = stable_hash(context_basis)
    context_json = json.dumps(context_basis, sort_keys=True, separators=(",", ":"))
    context_pack_ref = {
        "context_pack_artifact_id": "context/context_pack.json",
        "context_pack_id": context_basis["context_pack_id"],
        "context_pack_hash": context_hash,
        "hash_basis": "canonical_json",
        "selected_idea_ids": list(idea_ids),
        "candidate_evidence_pack_hashes": [],
        "candidate_evidence_section_count": 0,
    }
    context_pack_budget_report = {
        "context_pack": {
            "max_items": 1,
            "max_chars_per_item": 1500,
            "max_total_chars": 12000,
            "max_bytes": 65536,
            "raw_source_count": 1,
            "included_count": 1,
            "omitted_count": 0,
            "emitted_chars": len(context_json),
            "emitted_bytes": len(context_json.encode("utf-8")),
            "truncation_reason": None,
            "inclusion_reason": "minimal_live_smoke_context_reference",
        }
    }
    return context_pack_ref, context_pack_budget_report


def _finalize_smoke_task_packet(payload: dict[str, Any]) -> CodingTaskPacket:
    finalized = dict(payload)
    source_count = (
        len(finalized.get("idea_ids", []))
        + (1 if finalized.get("context_pack_ref") else 0)
        + len(finalized.get("contract_refs", {}))
    )
    source_count = max(1, source_count)
    for _ in range(3):
        task_packet_json = json.dumps(
            finalized,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        task_packet_bytes = task_packet_json.encode("utf-8")
        finalized["budget_report"] = {
            "task_packet": {
                "max_items": 16,
                "max_chars_per_item": 1500,
                "max_total_chars": max(12000, len(task_packet_json) + 512),
                "max_bytes": max(65536, len(task_packet_bytes) + 512),
                "raw_source_count": source_count,
                "included_count": source_count,
                "omitted_count": 0,
                "emitted_chars": len(task_packet_json),
                "emitted_bytes": len(task_packet_bytes),
                "truncation_reason": None,
                "inclusion_reason": "minimal_live_smoke_task_packet_context_and_contract_refs",
            }
        }
        hash_payload = dict(finalized)
        hash_payload["task_packet_hash"] = "pending"
        finalized["task_packet_hash"] = stable_hash(hash_payload)
    return CodingTaskPacket.model_validate(finalized)


def _live_manifest(
    *,
    run_dir: Path,
    task_packet: CodingTaskPacket,
    created_at: str,
    runtime_config: OpenCodeHarnessConfig,
    timeout_sec: int,
) -> OpenCodeJobManifest:
    workspace_path = run_dir / "opencode" / task_packet.task_packet_id
    required_outputs = {
        "candidate_module": "candidate.py",
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }
    return OpenCodeJobManifest(
        manifest_id=f"opencode_job_{task_packet.task_packet_id}",
        created_at=created_at,
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=task_packet.input_artifact_hashes,
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(workspace_path),
        timeout_sec=timeout_sec,
        command_template_hash=opencode_command_template_hash(runtime_config),
        redaction_status="not_scanned",
        required_outputs=required_outputs,
        allowed_output_paths=[*required_outputs.values(), "notes.md"],
        output_hashes={},
        validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
    )


def _hello_world_manifest(
    *,
    run_dir: Path,
    task_packet: CodingTaskPacket,
    created_at: str,
    runtime_config: OpenCodeHarnessConfig,
    timeout_sec: int,
) -> OpenCodeJobManifest:
    workspace_path = run_dir / "opencode" / task_packet.task_packet_id
    required_outputs = {
        "candidate_module": _HELLO_WORLD_PROGRAM_PATH,
        "candidate_metadata": "candidate_metadata.json",
        "run_log": "run/opencode.log",
        "file_hash_manifest": "run/file_hashes.json",
    }
    return OpenCodeJobManifest(
        manifest_id=f"opencode_job_{task_packet.task_packet_id}",
        created_at=created_at,
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=task_packet.input_artifact_hashes,
        coding_agent_profile=OPENCODE_REQUIRED_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(workspace_path),
        timeout_sec=timeout_sec,
        command_template_hash=opencode_command_template_hash(runtime_config),
        redaction_status="not_scanned",
        required_outputs=required_outputs,
        allowed_output_paths=[*required_outputs.values(), "notes.md"],
        output_hashes={},
        validation_intent={"smoke": "opencode_hello_world_no_simulator_rollout"},
    )


def _live_candidate_metadata() -> dict[str, Any]:
    return {
        "family": "direct_policy",
        "representation": "live_opencode_zero_order",
        "policy_search_representation": "direct_policy",
        "hypothesis": "Live OpenCode smoke candidate emits no replenishment actions.",
        "mdp_declaration": {
            "state_variables": {"reads": ["observation batch dimension"], "changes": []},
            "decision_variables": {
                "emits": "(B, |F|) nonnegative shipment quantities over eligible edge-SKU pairs",
                "changes": [],
            },
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": "simulator outputs only", "changes": []},
            "objective_function": {
                "training_proxy": None,
                "final_metric": "mean_total_cost",
                "changes": [],
            },
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy"],
        "device": "cpu",
        "budgets": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
        "task_packet_id": _LIVE_TASK_PACKET_ID,
        "idea_ids": ["live_opencode_smoke_idea"],
        "selector_decision_id": "live_opencode_smoke_selector",
        "artifact_output_dir": "candidates/live_opencode_smoke",
    }


def _hello_world_candidate_metadata() -> dict[str, Any]:
    return {
        "family": "direct_policy",
        "representation": "hello_world_program",
        "policy_search_representation": "direct_policy",
        "hypothesis": (
            "Live OpenCode smoke writes an executable hello-world program while "
            "exposing the repo candidate module interface."
        ),
        "mdp_declaration": {
            "state_variables": {"reads": [], "changes": []},
            "decision_variables": {"emits": [], "changes": []},
            "exogenous_information": {"reads": [], "changes": []},
            "transition_function": {"reads": [], "changes": []},
            "objective_function": {
                "training_proxy": None,
                "final_metric": "mean_total_cost",
                "changes": [],
            },
        },
        "allowed_imports": ["torch"],
        "mutation_scope": ["candidate_policy", "smoke_program"],
        "device": "cpu",
        "budgets": {"timeout_sec": 30, "memory_bytes": -1, "device": "cpu"},
        "task_packet_id": _HELLO_WORLD_TASK_PACKET_ID,
        "idea_ids": ["live_opencode_hello_world_smoke_idea"],
        "selector_decision_id": "live_opencode_hello_world_smoke_selector",
        "artifact_output_dir": "candidates/live_opencode_hello_world_smoke",
    }


def _live_prompt() -> str:
    metadata_json = json.dumps(_live_candidate_metadata(), indent=2, sort_keys=True)
    metadata_python = repr(_live_candidate_metadata())
    return f"""# Live OpenCode Smoke Candidate

Write exactly these candidate-local outputs and do not edit any other files:

1. `candidate.py`
2. `candidate_metadata.json`
3. optional `notes.md`

`candidate.py` must be a static-scan-clean direct policy:

```python
import torch

CANDIDATE_METADATA = {metadata_python}
CANDIDATE_GENERATED_BY_OPENCODE = True


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )
```

`candidate_metadata.json` must contain this JSON object:

```json
{metadata_json}
```

If `candidate_metadata_template.json` names a neural policy-search
representation, implement `CandidatePolicy` as a torch.nn.Module-backed policy.
Inside `act(observation, context)`, the observation is a flat 2-D torch.Tensor;
use observation values and `context.action_dim` to return output shape (B, |F|).
The evaluator owns action decoding. Keep act vectorized and device-native, with
setup outside rollout-facing act. Do not use `.cpu()`, `.numpy()`, `.item()`,
`tolist()`, tensor truthiness, tensor-to-Python conversion, per-environment
Python loops, filesystem, network, subprocess, or agent calls in act.

{_RUNTIME_HOT_PATH_PROMPT_CONTRACT}

Do not import simulator, evaluator, filesystem, process, network, random, or
configuration modules. Do not read `.env`. Do not change simulator semantics.
"""


def _hello_world_prompt() -> str:
    metadata_json = json.dumps(_hello_world_candidate_metadata(), indent=2, sort_keys=True)
    program_source = _hello_world_program_source(_hello_world_candidate_metadata())
    return f"""# Live OpenCode Hello World Smoke

Write exactly these candidate-local outputs and do not edit any other files:

1. `{_HELLO_WORLD_PROGRAM_PATH}` at the workspace root
2. `candidate_metadata.json` at the workspace root
3. optional `notes.md`

`{_HELLO_WORLD_PROGRAM_PATH}` is the manifest's candidate module for this smoke.
Standard candidate jobs use `candidate.py`; this smoke maps the candidate module
to `{_HELLO_WORLD_PROGRAM_PATH}` while preserving the same implementation
contract. The workspace also contains `task_packet.json` and
`candidate_metadata_template.json`.

`{_HELLO_WORLD_PROGRAM_PATH}` must contain this static-scan-clean Python program:

```python
{program_source.rstrip()}
```

`candidate_metadata.json` must contain this JSON object:

```json
{metadata_json}
```

Populate every field listed by `expected_outputs.required_metadata_fields` in
`candidate_metadata_template.json`.

If `candidate_metadata_template.json` names a neural policy-search
representation, implement `CandidatePolicy` as a torch.nn.Module-backed policy.
Inside `act(observation, context)`, the observation is a flat 2-D torch.Tensor;
use observation values and `context.action_dim` to return output shape (B, |F|).
The evaluator owns action decoding. Keep act vectorized and device-native, with
setup outside rollout-facing act. Do not use `.cpu()`, `.numpy()`, `.item()`,
`tolist()`, tensor truthiness, tensor-to-Python conversion, per-environment
Python loops, filesystem, network, subprocess, or agent calls in act.

{_RUNTIME_HOT_PATH_PROMPT_CONTRACT}

Do not import simulator, evaluator, process, random, or configuration modules.
Do not read `.env`. Do not change simulator semantics.
"""


def _hello_world_program_source(metadata: dict[str, Any]) -> str:
    metadata_python = repr(metadata)
    return f"""import torch

CANDIDATE_METADATA = {metadata_python}
{_HELLO_WORLD_MARKER} = True


class CandidatePolicy:
    family = "direct_policy"

    def reset(self, *, batch_size, device):
        self.batch_size = batch_size
        self.device = device

    def act(self, observation, context):
        return torch.zeros(
            observation.shape[0],
            context.action_dim,
            dtype=torch.float32,
            device=observation.device,
        )


def main() -> None:
    print("hello world")


if __name__ == "__main__":
    main()
"""


def _hidden_seed_ids(discovery_config_path: Path) -> list[int]:
    try:
        config = load_discovery_config(discovery_config_path)
        return list(load_seed_bundle(config.seeds.promotion).seed_ids)
    except Exception:
        return []


@contextmanager
def _scoped_credential_from_env_file(env_file: Path, key: str) -> Iterator[str]:
    existing = os.environ.get(key)
    if existing:
        yield existing
        return
    had_original = key in os.environ
    previous = os.environ.get(key)
    os.environ[key] = _load_credential_from_env_file(env_file, key)
    try:
        yield os.environ[key]
    finally:
        if had_original and previous is not None:
            os.environ[key] = previous
        else:
            os.environ.pop(key, None)


def _load_credential_from_env_file(env_file: Path, key: str) -> str:
    existing = os.environ.get(key)
    if existing:
        return existing
    if not env_file.exists():
        raise RuntimeError(f"credential variable {key} is not set and {env_file} is missing")
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = raw_value.strip()
        if value and value[0] in {"'", '"'}:
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = value.strip("'\"")
        return value
    raise RuntimeError(f"credential variable {key} is not set in {env_file}")


def _sha256_json(payload: Any) -> str:
    return _sha256_text(json.dumps(payload, separators=(",", ":"), sort_keys=True))


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = [
    "LiveNatOpenCodeSmokeResult",
    "LiveOpenCodeHelloWorldSmokeResult",
    "LiveOpenCodeSmokeResult",
    "run_live_nat_opencode_smoke",
    "run_live_opencode_hello_world_smoke",
    "run_live_opencode_smoke",
]
