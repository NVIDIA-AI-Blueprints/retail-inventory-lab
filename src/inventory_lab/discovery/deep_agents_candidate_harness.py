"""Deep Agents candidate implementation harness.

The harness validates candidate-local virtual workspace outputs before any
accepted candidate file is exported to durable artifacts. It does not define
simulator transitions, feasibility, rewards, costs, KPIs, baselines, seeds, or
promotion evidence.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import os
import pprint
import signal
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import FrameType
from typing import Any, get_args

from pydantic import ValidationError

from inventory_lab.config.discovery import DiscoveryCandidateConfig

from .artifacts import write_json_artifact
from .candidate_workspace_contract import (
    CANDIDATE_FILE_HASH_MANIFEST_PATH,
    CANDIDATE_METADATA_PATH,
    CANDIDATE_METADATA_TEMPLATE_PATH,
    CANDIDATE_MODULE_PATH,
    CANDIDATE_NOTES_PATH,
    CANDIDATE_PROMPT_PATH,
    CANDIDATE_RUN_LOG_PATH,
    CANDIDATE_SESSION_OUTPUT_PATH,
    CANDIDATE_TASK_PACKET_PATH,
    candidate_workspace_allowed_output_paths,
    candidate_workspace_required_outputs,
    evaluation_plan_requires_runtime_hot_path_contract,
    forbidden_candidate_workspace_prompt_path_references,
    missing_candidate_workspace_prompt_contract_tokens,
)
from .constants import (
    RUNTIME_HOT_PATH_CONTRACT_FIELD,
    RUNTIME_HOT_PATH_REQUIRED_FIELDS,
    RUNTIME_NEUTRAL_CODING_PROFILE,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    TS1_NEURAL_POLICY_REPRESENTATIONS,
    TS1_NEURAL_REQUIRED_FIELDS,
)
from .deep_agents_backends import backend_routes_hash, candidate_virtual_workspace_backends_config
from .deep_agents_permissions import (
    assert_candidate_implementation_profile_isolated,
    load_deep_agents_permissions_config,
    permission_profile_hash,
)
from .deep_agents_runner import (
    DeepAgentsCandidateRunner,
    DeepAgentsCandidateRunRequest,
    DeepAgentsCandidateRunResult,
    DeepAgentsGraphCandidateRunner,
)
from .models import (
    AgentRedactionStatus,
    CandidateHarnessManifest,
    CandidateHarnessRunRecord,
    CandidateHarnessRunStatus,
    CandidateImplementationProvenance,
    CandidateMetadata,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    ContractDiagnostic,
    FailureCategory,
    RuntimeHotPathContract,
    Ts1NeuralImplementationContract,
    contract_diagnostic,
)
from .prompts import stable_hash
from .seed_visibility import find_seed_id_leaks, redact_seed_id_tokens
from .static_scan import scan_candidate_source

DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG = Path(
    "configs/discovery/deep_agents/implement_candidate.yaml"
)
DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH = CANDIDATE_SESSION_OUTPUT_PATH
DEEP_AGENTS_CANDIDATE_RUN_MESSAGE = (
    f"Implement the candidate by reading only /task/{CANDIDATE_PROMPT_PATH}, "
    f"/task/{CANDIDATE_TASK_PACKET_PATH}, and "
    f"/task/{CANDIDATE_METADATA_TEMPLATE_PATH}. Write only "
    f"/workspace/{CANDIDATE_MODULE_PATH}, /workspace/{CANDIDATE_METADATA_PATH}, "
    f"and optional /workspace/{CANDIDATE_NOTES_PATH}."
)

_FAILURE_CATEGORIES = set(get_args(FailureCategory))
_BUILT_IN_FILESYSTEM_TOOL_NAMES = frozenset(
    {
        "edit",
        "edit_file",
        "glob",
        "grep",
        "ls",
        "read",
        "read_file",
        "write",
        "write_file",
    }
)
_FORBIDDEN_TOOL_MARKERS = ("shell", "bash", "subprocess", "mcp", "web", "http")
_AGENT_PROFILE_METADATA_MARKERS = ("gpt-", "openai", "nvidia", "nemotron")
_SOURCE_TREE_SKIP_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
)


@dataclass(frozen=True)
class CandidateHarnessOutputLimits:
    """Size caps for files accepted from the controlled virtual workspace."""

    max_file_bytes: int = 1_000_000
    max_total_bytes: int = 5_000_000
    max_file_count: int = 16
    memory_budget_bytes: int | None = None


@dataclass(frozen=True)
class CandidateHarnessResult:
    """Structured artifacts produced by the Deep Agents candidate harness."""

    manifest: CandidateHarnessManifest
    run_record: CandidateHarnessRunRecord
    output_summary: CandidateWorkspaceOutputSummary | None
    manifest_path: Path | None = None
    run_record_path: Path | None = None
    output_summary_path: Path | None = None
    accepted_artifact_dir: Path | None = None


@dataclass(frozen=True)
class DeepAgentsCandidateHarnessConfig:
    """Runtime settings for one Deep Agents candidate harness attempt."""

    workflow_config_path: Path = DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG
    coding_agent_profile: str = RUNTIME_NEUTRAL_CODING_PROFILE
    output_limits: CandidateHarnessOutputLimits = field(
        default_factory=CandidateHarnessOutputLimits
    )


class DeepAgentsCandidateHarnessError(ValueError):
    """Internal fail-closed harness error mapped to a run record."""

    def __init__(
        self,
        *,
        category: FailureCategory,
        reason: str,
        status: CandidateHarnessRunStatus = "rejected",
        redaction_status: AgentRedactionStatus = "passed",
        exit_code: int | None = None,
        timeout_exceeded: bool = False,
    ) -> None:
        if category not in _FAILURE_CATEGORIES:
            raise ValueError(f"unknown failure category: {category}")
        self.category = category
        self.reason = reason
        self.status = status
        self.redaction_status = redaction_status
        self.exit_code = exit_code
        self.timeout_exceeded = timeout_exceeded
        super().__init__(reason)


class DeepAgentsCandidateHarness:
    """Validate and export Deep Agents virtual candidate workspace outputs."""

    def __init__(
        self,
        *,
        runtime_config: DeepAgentsCandidateHarnessConfig | None = None,
        runner: DeepAgentsCandidateRunner | None = None,
    ) -> None:
        self.runtime_config = runtime_config or DeepAgentsCandidateHarnessConfig()
        self.runner = runner or DeepAgentsGraphCandidateRunner()

    def run(
        self,
        *,
        task_packet: CodingTaskPacket,
        prompt_text: str,
        hidden_seed_ids: Iterable[int],
        run_dir: Path,
        repo_root: Path | None = None,
        scaffold_files: Mapping[str, str] | None = None,
        manifest_path: Path | None = None,
    ) -> CandidateHarnessResult:
        return run_deep_agents_candidate_harness(
            task_packet=task_packet,
            prompt_text=prompt_text,
            hidden_seed_ids=hidden_seed_ids,
            run_dir=run_dir,
            repo_root=repo_root,
            runtime_config=self.runtime_config,
            runner=self.runner,
            scaffold_files=scaffold_files,
            manifest_path=manifest_path,
        )


def run_deep_agents_candidate_harness(
    *,
    task_packet: CodingTaskPacket,
    prompt_text: str,
    hidden_seed_ids: Iterable[int],
    run_dir: Path,
    repo_root: Path | None = None,
    runtime_config: DeepAgentsCandidateHarnessConfig | None = None,
    runner: DeepAgentsCandidateRunner | None = None,
    scaffold_files: Mapping[str, str] | None = None,
    manifest_path: Path | None = None,
) -> CandidateHarnessResult:
    """Execute one Deep Agents candidate harness attempt from validated inputs."""
    config = runtime_config or DeepAgentsCandidateHarnessConfig()
    candidate_runner = runner or DeepAgentsGraphCandidateRunner()
    root = (repo_root or Path.cwd()).resolve()
    resolved_run_dir = run_dir.resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _now()
    hidden = [int(seed) for seed in hidden_seed_ids]
    credential_values = _candidate_credential_values(config.workflow_config_path)
    manifest = _manifest(
        run_dir=resolved_run_dir,
        task_packet=task_packet,
        config=config,
    )
    resolved_manifest_path = manifest_path or (
        resolved_run_dir / "deep_agents" / "jobs" / f"{manifest.manifest_id}.json"
    )
    output_summary: CandidateWorkspaceOutputSummary | None = None
    accepted_artifact_dir: Path | None = None
    run_result: DeepAgentsCandidateRunResult | None = None

    try:
        _validate_runtime_config(config)
        _validate_task_contracts(manifest, task_packet, prompt_text)
        virtual_inputs = _virtual_workspace_inputs(
            task_packet=task_packet,
            prompt_text=prompt_text,
            scaffold_files=scaffold_files or {},
            hidden_seed_ids=hidden,
            credential_values=credential_values,
        )
        before_tree = _snapshot_source_tree(root, excluded_roots=(resolved_run_dir,))
        with _candidate_harness_time_limit(manifest.timeout_sec):
            run_result = candidate_runner.run(
                DeepAgentsCandidateRunRequest(
                    workflow_config_path=config.workflow_config_path,
                    virtual_input_files=virtual_inputs,
                    user_message=DEEP_AGENTS_CANDIDATE_RUN_MESSAGE,
                    hidden_seed_ids=hidden,
                    timeout_sec=manifest.timeout_sec,
                    max_file_bytes=config.output_limits.max_file_bytes,
                )
            )
        after_tree = _snapshot_source_tree(root, excluded_roots=(resolved_run_dir,))
        _assert_source_tree_unchanged(before_tree, after_tree)
        _validate_runner_boundary(run_result)
        if run_result.timeout_exceeded:
            raise DeepAgentsCandidateHarnessError(
                category="timeout",
                reason="Deep Agents candidate coding exceeded the configured timeout",
                status="timeout",
                timeout_exceeded=True,
            )
        session_text, redaction_report = _redacted_session_text(
            run_result.session_events,
            hidden_seed_ids=hidden,
            credential_values=credential_values,
        )
        _assert_no_session_credential_redactions(redaction_report)
        _assert_session_reads_stay_in_virtual_workspace(run_result.session_events)
        candidate_outputs = _validate_virtual_outputs(
            manifest=manifest,
            task_packet=task_packet,
            output_files=run_result.output_files,
            hidden_seed_ids=hidden,
            credential_values=credential_values,
        )
        candidate_outputs = _apply_pending_implementation_provenance(
            manifest=manifest,
            task_packet=task_packet,
            output_files=candidate_outputs,
            session_text=session_text,
        )
        _validate_virtual_outputs(
            manifest=manifest,
            task_packet=task_packet,
            output_files=candidate_outputs,
            hidden_seed_ids=hidden,
            credential_values=credential_values,
        )
        run_log_text = _run_log_text(
            run_result=run_result,
            redaction_report=redaction_report,
        )
        accepted_files = dict(candidate_outputs)
        accepted_files[CANDIDATE_RUN_LOG_PATH] = run_log_text
        output_hashes = _hash_accepted_outputs(
            accepted_files,
            session_text=session_text,
            limits=config.output_limits,
        )
        hash_manifest_text = _file_hash_manifest_text(
            output_hashes=output_hashes,
            session_text=session_text,
        )
        accepted_files[CANDIDATE_FILE_HASH_MANIFEST_PATH] = hash_manifest_text
        output_hashes[CANDIDATE_FILE_HASH_MANIFEST_PATH] = _sha256_text(hash_manifest_text)
        accepted_paths = sorted(output_hashes)
        accepted_artifact_dir = _export_accepted_outputs(
            run_dir=resolved_run_dir,
            task_packet=task_packet,
            accepted_files=accepted_files,
            accepted_paths=accepted_paths,
        )
        _write_session_output(accepted_artifact_dir, session_text)
        output_summary = _output_summary(
            manifest=manifest,
            accepted_paths=accepted_paths,
            output_hashes=output_hashes,
            run_result=run_result,
            session_text=session_text,
        )
        _scan_structured_artifact(
            output_summary.model_dump(mode="json"),
            hidden_seed_ids=hidden,
            credential_values=credential_values,
            artifact_name="candidate workspace output summary",
        )
        manifest = manifest.model_copy(
            update={
                "output_hashes": output_hashes,
                "redaction_status": "passed",
                **_runtime_metadata(run_result),
            }
        )
        _scan_structured_artifact(
            manifest.model_dump(mode="json"),
            hidden_seed_ids=hidden,
            credential_values=credential_values,
            artifact_name="Deep Agents candidate harness manifest",
        )
        run_record = _run_record(
            manifest=manifest,
            started_at=started_at,
            status="succeeded",
            redaction_status="passed",
            output_summary=output_summary,
            run_result=run_result,
            session_text=session_text,
        )
        _scan_structured_artifact(
            run_record.model_dump(mode="json"),
            hidden_seed_ids=hidden,
            credential_values=credential_values,
            artifact_name="Deep Agents candidate harness run record",
        )
    except DeepAgentsCandidateHarnessError as exc:
        run_record = _run_record(
            manifest=manifest,
            started_at=started_at,
            status=exc.status,
            redaction_status=exc.redaction_status,
            output_summary=None,
            failure_category=exc.category,
            failure_reason=exc.reason,
            exit_code=exc.exit_code,
            timeout_exceeded=exc.timeout_exceeded,
            contract_diagnostics=_candidate_harness_failure_diagnostics(
                category=exc.category,
                reason=exc.reason,
                manifest=manifest,
            ),
            run_result=run_result,
            session_text="",
        )
    except Exception as exc:
        status, category, reason, timeout_exceeded = _candidate_runner_failure_fields(exc)
        run_record = _run_record(
            manifest=manifest,
            started_at=started_at,
            status=status,
            redaction_status="passed",
            output_summary=None,
            failure_category=category,
            failure_reason=reason,
            contract_diagnostics=_candidate_harness_failure_diagnostics(
                category=category,
                reason=reason,
                manifest=manifest,
            ),
            run_result=run_result,
            session_text="",
            timeout_exceeded=timeout_exceeded,
        )

    run_record_path = _write_run_record(
        resolved_run_dir,
        run_record,
        hidden_seed_ids=hidden,
    )
    output_summary_path = (
        _write_output_summary(resolved_run_dir, output_summary, hidden_seed_ids=hidden)
        if output_summary is not None
        else None
    )
    write_json_artifact(
        resolved_manifest_path,
        manifest,
        hidden_seed_ids=hidden,
        scan_for_seed_leaks=True,
    )
    return CandidateHarnessResult(
        manifest=manifest,
        run_record=run_record,
        output_summary=output_summary,
        manifest_path=resolved_manifest_path,
        run_record_path=run_record_path,
        output_summary_path=output_summary_path,
        accepted_artifact_dir=accepted_artifact_dir,
    )


def deep_agents_candidate_command_template_hash(
    config: DeepAgentsCandidateHarnessConfig | None = None,
) -> str:
    """Hash the Deep Agents candidate-coding runtime template."""
    resolved = config or DeepAgentsCandidateHarnessConfig()
    from .deep_agents_graphs import load_deep_agents_workflow_config

    workflow = load_deep_agents_workflow_config(resolved.workflow_config_path)
    payload = {
        "runtime": "deep_agents",
        "workflow_config_path": resolved.workflow_config_path.as_posix(),
        "coding_agent_profile": resolved.coding_agent_profile,
        "candidate_coding_timeout_sec": _candidate_coding_timeout_sec(workflow),
        "workspace_backend": "state",
        "filesystem_tool_access": "built_in_filesystem_only",
        "custom_tools": [],
    }
    return stable_hash(payload)


def _validate_runtime_config(config: DeepAgentsCandidateHarnessConfig) -> None:
    if config.coding_agent_profile != RUNTIME_NEUTRAL_CODING_PROFILE:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="Deep Agents candidate harness requires the runtime-neutral coding profile",
        )
    if config.output_limits.max_file_bytes <= 0 or config.output_limits.max_total_bytes <= 0:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="Deep Agents candidate harness output byte limits must be positive",
        )
    try:
        from .deep_agents_graphs import load_deep_agents_workflow_config

        workflow = load_deep_agents_workflow_config(config.workflow_config_path)
        permissions = load_deep_agents_permissions_config(workflow.permissions_config)
        assert_candidate_implementation_profile_isolated(permissions)
    except Exception as exc:
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason=(
                "Deep Agents candidate permission profile does not satisfy isolation: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc


def _manifest(
    *,
    run_dir: Path,
    task_packet: CodingTaskPacket,
    config: DeepAgentsCandidateHarnessConfig,
) -> CandidateHarnessManifest:
    from .deep_agents_graphs import load_deep_agents_workflow_config

    workflow = load_deep_agents_workflow_config(config.workflow_config_path)
    route_config = candidate_virtual_workspace_backends_config(
        max_bytes=config.output_limits.max_file_bytes
    )
    permissions = load_deep_agents_permissions_config(workflow.permissions_config)
    return CandidateHarnessManifest(
        manifest_id=f"deep_agents_job_{task_packet.task_packet_id}",
        created_at=_now(),
        task_packet_id=task_packet.task_packet_id,
        prompt_hash=task_packet.prompt_hash,
        input_artifact_hashes=dict(task_packet.input_artifact_hashes),
        coding_agent_profile=RUNTIME_NEUTRAL_CODING_PROFILE,
        run_dir=str(run_dir),
        workspace_path=str(
            run_dir / "deep_agents" / "virtual_workspaces" / task_packet.task_packet_id
        ),
        timeout_sec=_candidate_coding_timeout_sec(workflow),
        command_template_hash=deep_agents_candidate_command_template_hash(config),
        redaction_status="not_scanned",
        required_outputs=candidate_workspace_required_outputs(),
        allowed_output_paths=candidate_workspace_allowed_output_paths(),
        output_hashes={},
        validation_intent={"review": "discover-review", "evaluation": "discover-evaluate"},
        candidate_harness_runtime="deep_agents",
        agent_runtime="deep_agents",
        graph_id=workflow.workflow.graph_id,
        backend_routes_hash=backend_routes_hash(route_config),
        permission_profile_hash=permission_profile_hash(
            permissions,
            "candidate_implementation_agent",
        ),
        virtual_workspace=True,
        filesystem_tool_access="built_in_filesystem_only",
    )


def _candidate_coding_timeout_sec(workflow: Any) -> int:
    """Return the workflow-owned wall-clock timeout for candidate coding."""
    if RUNTIME_NEUTRAL_CODING_PROFILE not in workflow.llms:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "Deep Agents candidate workflow must declare "
                f"{RUNTIME_NEUTRAL_CODING_PROFILE} model profile"
            ),
        )
    profile = workflow.llms[RUNTIME_NEUTRAL_CODING_PROFILE]
    per_request_timeout_sec = max(1, math.ceil(float(profile.timeout_sec)))
    attempt_count = int(profile.retries) + 1
    minimum_total_sec = per_request_timeout_sec * attempt_count
    configured = workflow.general.get("candidate_coding_timeout_sec")
    if configured is None:
        return minimum_total_sec
    if isinstance(configured, bool):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="candidate_coding_timeout_sec must be a positive integer",
        )
    try:
        value = int(configured)
    except (TypeError, ValueError) as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="candidate_coding_timeout_sec must be a positive integer",
        ) from exc
    if value <= 0:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="candidate_coding_timeout_sec must be positive",
        )
    if value < minimum_total_sec:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "candidate_coding_timeout_sec must cover the configured model "
                "timeout and retry budget: "
                f"{value}s < {minimum_total_sec}s"
            ),
        )
    return value


@contextlib.contextmanager
def _candidate_harness_time_limit(timeout_sec: int) -> Iterator[None]:
    """Bound the live candidate-coding runner by the manifest timeout."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_timeout(_signum: int, _frame: FrameType | None) -> None:
        raise DeepAgentsCandidateHarnessError(
            category="timeout",
            reason=(
                "Deep Agents candidate coding exceeded configured "
                f"candidate_coding_timeout_sec={timeout_sec}s"
            ),
            status="timeout",
            timeout_exceeded=True,
        )

    previous_handler = signal.signal(signal.SIGALRM, _handle_timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def _validate_task_contracts(
    manifest: CandidateHarnessManifest,
    task_packet: CodingTaskPacket,
    prompt_text: str,
) -> None:
    _validate_task_packet_context_contracts(task_packet)
    _validate_task_packet_workspace_output_contract(manifest, task_packet)
    _validate_prompt_text_contract(
        prompt_text,
        require_runtime_hot_path=evaluation_plan_requires_runtime_hot_path_contract(
            task_packet.evaluation_plan
        ),
        require_ts1_neural_contract=(
            "ts1_neural_implementation_contract" in task_packet.candidate_api_contract
        ),
    )


def _validate_prompt_text_contract(
    prompt_text: str,
    *,
    require_runtime_hot_path: bool,
    require_ts1_neural_contract: bool,
) -> None:
    missing = missing_candidate_workspace_prompt_contract_tokens(
        prompt_text,
        require_runtime_hot_path=require_runtime_hot_path,
        require_ts1_neural_contract=require_ts1_neural_contract,
    )
    if missing:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate workspace prompt artifact missing required implementation "
                f"contract token(s): {missing}"
            ),
        )
    forbidden_paths = forbidden_candidate_workspace_prompt_path_references(prompt_text)
    if forbidden_paths:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate workspace prompt artifact references candidate-invisible run-dir "
                "artifact path(s); prompts may instruct reads only from the controlled "
                f"workspace contract files: {forbidden_paths}"
            ),
        )


def _validate_task_packet_context_contracts(task_packet: CodingTaskPacket) -> None:
    context_ref = task_packet.context_pack_ref
    context_hash = context_ref.get("context_pack_hash") if context_ref else None
    if not isinstance(context_hash, str) or not context_hash.strip():
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket is missing a context_pack_ref.context_pack_hash",
        )
    context_artifact_id = context_ref.get("context_pack_artifact_id")
    if not isinstance(context_artifact_id, str) or not context_artifact_id.strip():
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket is missing a context_pack_ref.context_pack_artifact_id",
        )
    recorded_context_hash = task_packet.input_artifact_hashes.get(context_artifact_id.strip())
    if recorded_context_hash != context_hash.strip():
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket input_artifact_hashes must cite the context pack hash",
        )
    if "task_packet" not in task_packet.budget_report:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket is missing a task_packet budget report",
        )
    task_budget = task_packet.budget_report["task_packet"]
    if task_budget.emitted_chars > task_budget.max_total_chars:
        raise DeepAgentsCandidateHarnessError(
            category="memory_budget_exceeded",
            reason="CodingTaskPacket JSON exceeds the configured char budget",
        )
    if task_budget.max_bytes is not None and task_budget.emitted_bytes > task_budget.max_bytes:
        raise DeepAgentsCandidateHarnessError(
            category="memory_budget_exceeded",
            reason="CodingTaskPacket JSON exceeds the configured byte budget",
        )
    _validate_task_packet_runtime_hot_path_contract(task_packet)
    _validate_contract_ref(
        task_packet,
        "candidate_api_contract",
        task_packet.candidate_api_contract,
    )
    _validate_contract_ref(
        task_packet,
        "governance_constraints",
        task_packet.governance_constraints,
    )
    _validate_contract_ref(task_packet, "evaluation_plan", task_packet.evaluation_plan)
    _validate_task_packet_candidate_contract(task_packet)


def _validate_task_packet_workspace_output_contract(
    manifest: CandidateHarnessManifest,
    task_packet: CodingTaskPacket,
) -> None:
    expected_outputs = task_packet.expected_outputs
    candidate_file = _expected_output_path(
        expected_outputs,
        "candidate_file",
        "candidate_module",
        "program_file",
        "workspace_candidate_file",
    )
    metadata_file = _expected_output_path(
        expected_outputs,
        "candidate_metadata_file",
        "candidate_metadata",
        "workspace_candidate_metadata_file",
    )
    required_candidate = manifest.required_outputs.get("candidate_module")
    required_metadata = manifest.required_outputs.get("candidate_metadata")
    if candidate_file != required_candidate:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket expected_outputs.candidate_file must match the "
                f"candidate workspace required output {required_candidate!r}; got "
                f"{candidate_file!r}"
            ),
        )
    if metadata_file != required_metadata:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket expected_outputs.candidate_metadata_file must match "
                f"the candidate workspace required output {required_metadata!r}; got "
                f"{metadata_file!r}"
            ),
        )
    if required_candidate is None or "/" in PurePosixPath(required_candidate).as_posix():
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                f"Candidate module path must be a workspace-root file, got {required_candidate!r}"
            ),
        )
    if required_metadata != CANDIDATE_METADATA_PATH:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate metadata path must remain the canonical "
                f"workspace root path {CANDIDATE_METADATA_PATH!r}"
            ),
        )
    for relative in (required_candidate, required_metadata):
        if relative not in manifest.allowed_output_paths:
            raise DeepAgentsCandidateHarnessError(
                category="static_check_failed",
                reason=f"Candidate workspace required output is not allowlisted: {relative}",
            )


def _expected_output_path(expected_outputs: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = expected_outputs.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    workspace_outputs = expected_outputs.get("workspace_outputs")
    if isinstance(workspace_outputs, Mapping):
        for key in keys:
            value = workspace_outputs.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _validate_contract_ref(
    task_packet: CodingTaskPacket,
    name: str,
    payload: Mapping[str, Any],
) -> None:
    ref = task_packet.contract_refs.get(name)
    if not isinstance(ref, dict):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=f"CodingTaskPacket is missing contract ref for {name}",
        )
    digest = ref.get("hash")
    if digest != _stable_contract_hash(payload):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=f"CodingTaskPacket contract hash mismatch for {name}",
        )


def _stable_contract_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _validate_task_packet_candidate_contract(task_packet: CodingTaskPacket) -> None:
    try:
        metadata = CandidateMetadata.model_validate(task_packet.candidate_metadata_template)
    except ValidationError as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket candidate_metadata_template is invalid: "
                f"{_validation_summary(exc)}"
            ),
        ) from exc

    _reject_agent_profile_candidate_metadata(metadata)
    action_shape = _required_candidate_action_shape(task_packet)
    try:
        DiscoveryCandidateConfig(
            family=metadata.family,
            representations=[metadata.representation],
            policy_search_representations=[metadata.policy_search_representation],
            implementation_mechanisms=[metadata.implementation_mechanism],
            action_formats=[metadata.action_format],
            action_shape=action_shape,
            allowed_imports=metadata.allowed_imports,
            mutation_scope=metadata.mutation_scope,
        )
    except ValidationError as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket candidate_metadata_template does not match "
                f"the discovery candidate contract: {_validation_summary(exc)}"
            ),
        ) from exc
    _validate_task_packet_ts1_neural_contract(task_packet)


def _validate_task_packet_runtime_hot_path_contract(task_packet: CodingTaskPacket) -> None:
    if not evaluation_plan_requires_runtime_hot_path_contract(task_packet.evaluation_plan):
        return
    evaluation_contract = task_packet.evaluation_plan.get(RUNTIME_HOT_PATH_CONTRACT_FIELD)
    if not isinstance(evaluation_contract, Mapping):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                f"CodingTaskPacket evaluation_plan must include {RUNTIME_HOT_PATH_CONTRACT_FIELD}"
            ),
        )
    missing = sorted(set(RUNTIME_HOT_PATH_REQUIRED_FIELDS) - set(evaluation_contract))
    if missing:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=f"CodingTaskPacket runtime hot-path contract is missing field(s): {missing}",
        )
    try:
        RuntimeHotPathContract.model_validate(evaluation_contract)
    except ValidationError as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                f"CodingTaskPacket runtime hot-path contract is invalid: {_validation_summary(exc)}"
            ),
        ) from exc


def _validate_task_packet_ts1_neural_contract(task_packet: CodingTaskPacket) -> None:
    metadata_template = task_packet.candidate_metadata_template
    representation = str(
        metadata_template.get(
            "policy_search_representation",
            metadata_template.get("representation", ""),
        )
    )
    contract_payload = task_packet.candidate_api_contract.get(
        TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD
    )
    if not isinstance(contract_payload, Mapping):
        if representation not in TS1_NEURAL_POLICY_REPRESENTATIONS:
            return
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket candidate_api_contract is missing "
                f"{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}"
            ),
        )
    missing_fields = sorted(set(TS1_NEURAL_REQUIRED_FIELDS) - set(contract_payload))
    if missing_fields:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract is missing "
                f"field(s): {missing_fields}"
            ),
        )
    try:
        contract = Ts1NeuralImplementationContract.model_validate(contract_payload)
    except ValidationError as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract is invalid: "
                f"{_validation_summary(exc)}"
            ),
        ) from exc

    if ".cursor/skills" in json.dumps(contract_payload, sort_keys=True, default=str):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract must not expose "
                "repo-local skill paths"
            ),
        )
    if representation not in TS1_NEURAL_POLICY_REPRESENTATIONS:
        return
    if representation not in contract.policy_search_representations:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract does not cover "
                f"template representation {representation!r}"
            ),
        )
    if metadata_template.get("action_format") != contract.action_format:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=(
                "Neural candidate metadata_template must declare raw_representation "
                "for evaluator-owned action decoding"
            ),
        )
    if metadata_template.get("uses_observation") is not True:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="Neural candidate metadata_template must declare uses_observation=true",
        )
    if not metadata_template.get("action_decoder"):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="Neural candidate metadata_template must declare evaluator-owned action_decoder",
        )
    feature_contract = metadata_template.get("feature_contract")
    if not isinstance(feature_contract, Mapping) or not feature_contract:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="Neural candidate metadata_template must declare feature_contract",
        )


def _required_candidate_action_shape(task_packet: CodingTaskPacket) -> str:
    action_shape = task_packet.candidate_api_contract.get("action_shape")
    if not isinstance(action_shape, str) or not action_shape.strip():
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket candidate_api_contract must include action_shape",
        )
    return action_shape.strip()


def _reject_agent_profile_candidate_metadata(metadata: CandidateMetadata) -> None:
    for field_name in ("family", "representation", "policy_search_representation"):
        value = str(getattr(metadata, field_name)).strip().lower()
        if "/" in value or any(marker in value for marker in _AGENT_PROFILE_METADATA_MARKERS):
            raise DeepAgentsCandidateHarnessError(
                category="static_check_failed",
                reason=(
                    "CodingTaskPacket candidate_metadata_template must describe an "
                    f"inventory candidate, not an agent/model profile in {field_name}={value!r}"
                ),
            )


def _validate_candidate_metadata_matches_task_packet(
    metadata_payload: Mapping[str, Any],
    *,
    task_packet: CodingTaskPacket,
) -> None:
    template = task_packet.candidate_metadata_template
    contract_fields = (
        "family",
        "representation",
        "policy_search_representation",
        "implementation_mechanism",
        "action_format",
        "allowed_imports",
        "mutation_scope",
        "device",
        "budgets",
        "preflight_budget",
        "execution_budget",
        "task_packet_id",
        "idea_ids",
        "selector_decision_id",
        "artifact_output_dir",
    )
    mismatches: list[str] = []
    for field_name in contract_fields:
        if field_name not in template:
            continue
        if metadata_payload.get(field_name) != template[field_name]:
            mismatches.append(field_name)
    if mismatches:
        raise DeepAgentsCandidateHarnessError(
            category="semantic_drift",
            reason=(
                "candidate_metadata.json changed task-packet-owned contract field(s): "
                f"{mismatches}. Candidate harness output must preserve "
                "candidate_metadata_template for representation, action format, "
                "mechanism, lineage, imports, mutation scope, device, and budgets."
            ),
        )


def _static_scan_config(
    metadata: CandidateMetadata,
    task_packet: CodingTaskPacket,
) -> DiscoveryCandidateConfig:
    action_shape = _required_candidate_action_shape(task_packet)
    return DiscoveryCandidateConfig(
        family=metadata.family,
        representations=[metadata.representation],
        policy_search_representations=[metadata.policy_search_representation],
        implementation_mechanisms=[metadata.implementation_mechanism],
        action_formats=[metadata.action_format],
        action_shape=action_shape,
        allowed_imports=metadata.allowed_imports,
        mutation_scope=metadata.mutation_scope,
    )


def _virtual_workspace_inputs(
    *,
    task_packet: CodingTaskPacket,
    prompt_text: str,
    scaffold_files: Mapping[str, str],
    hidden_seed_ids: Sequence[int],
    credential_values: Sequence[str],
) -> dict[str, str]:
    inputs = {
        f"/task/{CANDIDATE_TASK_PACKET_PATH}": json.dumps(
            task_packet.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        f"/task/{CANDIDATE_PROMPT_PATH}": prompt_text,
        f"/task/{CANDIDATE_METADATA_TEMPLATE_PATH}": json.dumps(
            task_packet.candidate_metadata_template,
            indent=2,
            sort_keys=True,
        )
        + "\n",
    }
    for path, content in scaffold_files.items():
        _validate_relative_output_path(path, "scaffold_files")
        if path not in {CANDIDATE_MODULE_PATH, CANDIDATE_METADATA_PATH, CANDIDATE_NOTES_PATH}:
            raise DeepAgentsCandidateHarnessError(
                category="forbidden_side_effect",
                reason=f"scaffold file path is not allowlisted: {path}",
            )
        inputs[f"/task/scaffold/{path}"] = content
    for path, content in inputs.items():
        _scan_text(
            content,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=path,
        )
    return inputs


def _validate_runner_boundary(run_result: DeepAgentsCandidateRunResult) -> None:
    for path in run_result.symlink_paths:
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason=f"virtual workspace output uses a symlink: {path}",
        )
    forbidden_tools = []
    for tool in run_result.tool_calls:
        normalized = tool.strip().lower()
        if normalized not in _BUILT_IN_FILESYSTEM_TOOL_NAMES or any(
            marker in normalized for marker in _FORBIDDEN_TOOL_MARKERS
        ):
            forbidden_tools.append(tool)
    if forbidden_tools:
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason=(
                "Deep Agents candidate coding used non-filesystem or custom tool(s): "
                f"{sorted(forbidden_tools)}"
            ),
        )


def _validate_virtual_outputs(
    *,
    manifest: CandidateHarnessManifest,
    task_packet: CodingTaskPacket,
    output_files: Mapping[str, str],
    hidden_seed_ids: Sequence[int],
    credential_values: Sequence[str],
) -> dict[str, str]:
    allowed_candidate_outputs = {
        CANDIDATE_MODULE_PATH,
        CANDIDATE_METADATA_PATH,
        CANDIDATE_NOTES_PATH,
    }
    normalized: dict[str, str] = {}
    for raw_path, content in output_files.items():
        relative = _normalize_relative_path(raw_path, "candidate output")
        if relative not in allowed_candidate_outputs:
            raise DeepAgentsCandidateHarnessError(
                category="forbidden_side_effect",
                reason=f"virtual workspace file is not allowlisted: {relative}",
            )
        normalized[relative] = content
        _scan_text(
            content,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=relative,
        )
    missing = [
        relative
        for relative in (
            manifest.required_outputs["candidate_module"],
            manifest.required_outputs["candidate_metadata"],
        )
        if relative not in normalized
    ]
    if missing:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=f"Deep Agents missing required output(s): {missing}",
        )
    try:
        metadata_payload = json.loads(normalized[CANDIDATE_METADATA_PATH])
    except json.JSONDecodeError as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="candidate metadata is not valid JSON",
        ) from exc
    if not isinstance(metadata_payload, dict):
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason="candidate metadata must be a JSON object",
        )
    try:
        metadata = CandidateMetadata.model_validate(metadata_payload)
    except ValidationError as exc:
        raise DeepAgentsCandidateHarnessError(
            category="static_check_failed",
            reason=f"candidate metadata is invalid: {_validation_summary(exc)}",
        ) from exc
    _validate_candidate_metadata_matches_task_packet(
        metadata_payload,
        task_packet=task_packet,
    )
    scan_result = scan_candidate_source(
        normalized[CANDIDATE_MODULE_PATH],
        _static_scan_config(metadata, task_packet),
        candidate_source_path="<deep_agents_virtual_workspace>/candidate.py",
    )
    if not scan_result.passed:
        category = (
            scan_result.findings[0].category if scan_result.findings else "static_check_failed"
        )
        raise DeepAgentsCandidateHarnessError(
            category=category,
            reason=scan_result.failure_reason(),
        )
    return normalized


def _apply_pending_implementation_provenance(
    *,
    manifest: CandidateHarnessManifest,
    task_packet: CodingTaskPacket,
    output_files: Mapping[str, str],
    session_text: str,
) -> dict[str, str]:
    metadata = CandidateMetadata.model_validate(json.loads(output_files[CANDIDATE_METADATA_PATH]))
    metadata_payload = metadata.model_dump(mode="json")
    source_diff_hash = _source_diff_hash(
        task_packet=task_packet,
        candidate_source=output_files[CANDIDATE_MODULE_PATH],
        metadata_source=output_files[CANDIDATE_METADATA_PATH],
    )
    accepted_paths = sorted(output_files)
    output_summary_hash = _output_summary_contract_hash(
        manifest=manifest,
        accepted_paths=accepted_paths,
        session_text=session_text,
    )
    provenance = CandidateImplementationProvenance(
        task_packet_hash=task_packet.task_packet_hash,
        prompt_hash=manifest.prompt_hash,
        source_diff_hash=source_diff_hash,
        output_summary_hash=output_summary_hash,
        review_status="blocked",
        accepted_rejected_reason="pending_deterministic_review",
        candidate_harness_manifest_path=(
            Path("deep_agents") / "jobs" / f"{manifest.manifest_id}.json"
        ).as_posix(),
        candidate_harness_run_record_path=(
            Path("deep_agents") / "runs" / f"{manifest.manifest_id}_run.json"
        ).as_posix(),
        candidate_workspace_output_summary_path=(
            Path("deep_agents") / "runs" / f"{manifest.manifest_id}_outputs.json"
        ).as_posix(),
    )
    metadata_payload["implementation_provenance"] = provenance.model_dump(mode="json")
    updated = dict(output_files)
    updated[CANDIDATE_METADATA_PATH] = json.dumps(metadata_payload, indent=2, sort_keys=True) + "\n"
    updated[CANDIDATE_MODULE_PATH] = _candidate_source_with_metadata_assignment(
        output_files[CANDIDATE_MODULE_PATH],
        metadata_payload,
    )
    return updated


def _candidate_source_with_metadata_assignment(
    source: str,
    metadata_payload: Mapping[str, Any],
) -> str:
    assignment = f"CANDIDATE_METADATA = {pprint.pformat(dict(metadata_payload), sort_dicts=True)}\n"
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return f"{source.rstrip()}\n\n{assignment}"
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
        return "".join(lines)
    return f"{source.rstrip()}\n\n{assignment}"


def _hash_accepted_outputs(
    accepted_files: Mapping[str, str],
    *,
    session_text: str,
    limits: CandidateHarnessOutputLimits,
) -> dict[str, str]:
    if len(accepted_files) + 1 > limits.max_file_count:
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason="accepted output file count exceeds configured limit",
        )
    total_bytes = len(session_text.encode("utf-8"))
    output_hashes: dict[str, str] = {}
    for path, content in accepted_files.items():
        size = len(content.encode("utf-8"))
        if size > limits.max_file_bytes:
            raise DeepAgentsCandidateHarnessError(
                category="forbidden_side_effect",
                reason=f"accepted output exceeds per-file size limit: {path}",
            )
        total_bytes += size
        output_hashes[path] = _sha256_text(content)
    if total_bytes > limits.max_total_bytes:
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason="accepted output bytes exceed configured total limit",
        )
    if limits.memory_budget_bytes is not None and total_bytes > limits.memory_budget_bytes:
        raise DeepAgentsCandidateHarnessError(
            category="memory_budget_exceeded",
            reason="accepted output bytes exceed configured memory budget",
        )
    return output_hashes


def _export_accepted_outputs(
    *,
    run_dir: Path,
    task_packet: CodingTaskPacket,
    accepted_files: Mapping[str, str],
    accepted_paths: Sequence[str],
) -> Path:
    artifact_dir = run_dir / _relative_path(task_packet.artifact_output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for relative in accepted_paths:
        if relative not in accepted_files:
            raise DeepAgentsCandidateHarnessError(
                category="forbidden_side_effect",
                reason=f"cannot export missing accepted output: {relative}",
            )
        destination = artifact_dir / _relative_path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(accepted_files[relative], encoding="utf-8")
    return artifact_dir


def _output_summary(
    *,
    manifest: CandidateHarnessManifest,
    accepted_paths: Sequence[str],
    output_hashes: Mapping[str, str],
    run_result: DeepAgentsCandidateRunResult,
    session_text: str,
) -> CandidateWorkspaceOutputSummary:
    return CandidateWorkspaceOutputSummary(
        output_summary_id=f"{manifest.manifest_id}_outputs",
        task_packet_id=manifest.task_packet_id,
        prompt_hash=manifest.prompt_hash,
        input_artifact_hashes=manifest.input_artifact_hashes,
        coding_agent_profile=RUNTIME_NEUTRAL_CODING_PROFILE,
        run_dir=manifest.run_dir,
        workspace_path=manifest.workspace_path,
        timeout_sec=manifest.timeout_sec,
        command_template_hash=manifest.command_template_hash,
        redaction_status="passed",
        candidate_module_path=manifest.required_outputs["candidate_module"],
        candidate_metadata_path=manifest.required_outputs["candidate_metadata"],
        run_log_path=manifest.required_outputs["run_log"],
        file_hash_manifest_path=manifest.required_outputs["file_hash_manifest"],
        candidate_session_output_reference=DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH,
        candidate_session_output_hash=_sha256_text(session_text),
        validation_intent=manifest.validation_intent,
        accepted_output_paths=list(accepted_paths),
        output_hashes=dict(output_hashes),
        **_runtime_metadata(run_result),
    )


def _run_record(
    *,
    manifest: CandidateHarnessManifest,
    started_at: str,
    status: CandidateHarnessRunStatus,
    redaction_status: AgentRedactionStatus,
    output_summary: CandidateWorkspaceOutputSummary | None,
    run_result: DeepAgentsCandidateRunResult | None,
    session_text: str,
    failure_category: FailureCategory | None = None,
    failure_reason: str | None = None,
    contract_diagnostics: Sequence[ContractDiagnostic] = (),
    exit_code: int | None = None,
    timeout_exceeded: bool = False,
) -> CandidateHarnessRunRecord:
    runtime_metadata = (
        _runtime_metadata(run_result)
        if run_result is not None
        else _manifest_runtime_metadata(manifest)
    )
    return CandidateHarnessRunRecord(
        run_record_id=f"{manifest.manifest_id}_run",
        manifest_id=manifest.manifest_id,
        task_packet_id=manifest.task_packet_id,
        prompt_hash=manifest.prompt_hash,
        input_artifact_hashes=manifest.input_artifact_hashes,
        coding_agent_profile=RUNTIME_NEUTRAL_CODING_PROFILE,
        run_dir=manifest.run_dir,
        workspace_path=manifest.workspace_path,
        timeout_sec=manifest.timeout_sec,
        command_template_hash=manifest.command_template_hash,
        redaction_status=redaction_status,
        status=status,
        started_at=started_at,
        completed_at=_now(),
        exit_code=0 if status == "succeeded" else exit_code,
        timeout_exceeded=timeout_exceeded,
        run_log_path=manifest.required_outputs["run_log"],
        file_hash_manifest_path=manifest.required_outputs["file_hash_manifest"],
        candidate_session_output_reference=DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH,
        candidate_session_output_hash=_sha256_text(session_text),
        validation_intent=manifest.validation_intent,
        accepted_output_paths=(
            [] if output_summary is None else output_summary.accepted_output_paths
        ),
        output_hashes={} if output_summary is None else output_summary.output_hashes,
        output_summary=output_summary,
        failure_category=failure_category,
        failure_reason=failure_reason,
        contract_diagnostics=list(contract_diagnostics),
        **runtime_metadata,
    )


def _candidate_runner_failure_fields(
    exc: Exception,
) -> tuple[CandidateHarnessRunStatus, FailureCategory, str, bool]:
    if _is_candidate_runner_timeout(exc):
        return (
            "timeout",
            "timeout",
            f"Deep Agents candidate runner timed out: {type(exc).__name__}: {exc}",
            True,
        )
    return (
        "failed",
        "import_failed",
        f"Deep Agents candidate runner failed: {type(exc).__name__}: {exc}",
        False,
    )


def _is_candidate_runner_timeout(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in (
            "timeout",
            "timed out",
            "readtimeouterror",
            "connecttimeouterror",
            "apitimesouterror",
        )
    )


def _candidate_harness_failure_diagnostics(
    *,
    category: FailureCategory,
    reason: str,
    manifest: CandidateHarnessManifest,
) -> list[ContractDiagnostic]:
    impact = _candidate_harness_failure_impact(category, reason)
    return [
        contract_diagnostic(
            code=f"CANDIDATE_HARNESS_{str(category).upper()}",
            severity="error",
            classification_impact=impact,
            missing_or_invalid_field=_candidate_harness_failure_field(reason),
            producer="Deep Agents candidate harness",
            consumer="discover-implement-candidate and discover-run NN artifact accounting",
            owner="Runtime-neutral candidate harness artifact contract",
            owning_contract="src/inventory_lab/discovery/deep_agents_candidate_harness.py",
            path_or_command=manifest.manifest_id,
            redacted_remediation_hint=_candidate_harness_failure_hint(reason, impact),
        )
    ]


def _candidate_harness_failure_impact(category: FailureCategory, reason: str) -> str:
    if category == "timeout":
        return "blocked_environment"
    if _is_deep_agents_environment_reason(reason):
        return "blocked_environment"
    return "blocked_artifact_contract"


def _is_deep_agents_environment_reason(reason: str) -> bool:
    normalized = reason.lower()
    return any(
        marker in normalized
        for marker in (
            "required model credential environment variable is unset",
            "credential environment variable",
            "missing model credential",
            "model credential",
            "missing api key",
            "api key is missing",
            "deepagents",
            "deep agents runtime",
            "modulenotfounderror",
            "importerror",
            "apitimesouterror",
            "request timed out",
            "readtimeout",
            "connecttimeout",
            "connection error",
            "service unavailable",
            "rate limit",
            "too many requests",
        )
    )


def _candidate_harness_failure_field(reason: str) -> str:
    normalized = reason.lower()
    if "missing required output" in normalized:
        return "candidate_workspace_required_outputs"
    if "metadata is not valid json" in normalized or "candidate metadata" in normalized:
        return CANDIDATE_METADATA_PATH
    if "timeout" in normalized or "timed out" in normalized:
        return "candidate_harness_runtime.timeout_sec"
    if "credential" in normalized:
        return "deep_agents.llms[].credential_env"
    return "candidate_harness_run_record.failure_reason"


def _candidate_harness_failure_hint(reason: str, impact: str) -> str:
    if "timeout" in reason.lower() or "timed out" in reason.lower():
        return (
            "Retry when the configured model provider is available, or adjust the "
            "Deep Agents candidate_coding_timeout_sec and model timeout profile together."
        )
    if impact == "blocked_environment":
        return (
            "Provide the missing Deep Agents runtime or model credential without printing values."
        )
    if "missing required output" in reason.lower():
        return "Regenerate the virtual workspace with all required candidate harness outputs."
    return "Repair malformed candidate harness output artifacts before evaluation handoff."


def _runtime_metadata(run_result: DeepAgentsCandidateRunResult) -> dict[str, Any]:
    return {
        "candidate_harness_runtime": "deep_agents",
        "agent_runtime": "deep_agents",
        "graph_id": run_result.graph_id or "discovery_deep_agents_implement_candidate",
        "thread_id": run_result.thread_id,
        "run_id": run_result.run_id,
        "backend_routes_hash": run_result.backend_routes_hash,
        "permission_profile_hash": run_result.permission_profile_hash,
        "virtual_workspace": True,
        "filesystem_tool_access": "built_in_filesystem_only",
    }


def _manifest_runtime_metadata(manifest: CandidateHarnessManifest) -> dict[str, Any]:
    return {
        "candidate_harness_runtime": "deep_agents",
        "agent_runtime": "deep_agents",
        "graph_id": manifest.graph_id,
        "thread_id": manifest.thread_id,
        "run_id": manifest.run_id,
        "backend_routes_hash": manifest.backend_routes_hash,
        "permission_profile_hash": manifest.permission_profile_hash,
        "virtual_workspace": True,
        "filesystem_tool_access": "built_in_filesystem_only",
    }


def _write_run_record(
    run_dir: Path,
    run_record: CandidateHarnessRunRecord,
    *,
    hidden_seed_ids: Iterable[int],
) -> Path:
    return write_json_artifact(
        run_dir / "deep_agents" / "runs" / f"{run_record.run_record_id}.json",
        run_record,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _write_output_summary(
    run_dir: Path,
    output_summary: CandidateWorkspaceOutputSummary,
    *,
    hidden_seed_ids: Iterable[int],
) -> Path:
    return write_json_artifact(
        run_dir / "deep_agents" / "runs" / f"{output_summary.output_summary_id}.json",
        output_summary,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _write_session_output(artifact_dir: Path, session_text: str) -> None:
    path = artifact_dir / _relative_path(DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(session_text, encoding="utf-8")


def _file_hash_manifest_text(
    *,
    output_hashes: Mapping[str, str],
    session_text: str,
) -> str:
    payload = {
        "accepted_output_hashes": dict(sorted(output_hashes.items())),
        "candidate_session_output_hash": _sha256_text(session_text),
        "candidate_session_output_reference": DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _run_log_text(
    *,
    run_result: DeepAgentsCandidateRunResult,
    redaction_report: Mapping[str, Mapping[str, int]],
) -> str:
    payload = {
        "candidate_harness_runtime": "deep_agents",
        "shell": False,
        "mcp": False,
        "web": False,
        "custom_tools": False,
        "filesystem_tool_access": "built_in_filesystem_only",
        "virtual_workspace": True,
        "graph_id": run_result.graph_id,
        "thread_id": run_result.thread_id,
        "run_id": run_result.run_id,
        "backend_routes_hash": run_result.backend_routes_hash,
        "permission_profile_hash": run_result.permission_profile_hash,
        "process_output_redaction": dict(redaction_report),
        "tool_calls": list(run_result.tool_calls),
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _redacted_session_text(
    events: Sequence[Mapping[str, Any]],
    *,
    hidden_seed_ids: Sequence[int],
    credential_values: Sequence[str],
) -> tuple[str, dict[str, dict[str, int]]]:
    original = "".join(json.dumps(event, sort_keys=True, default=str) + "\n" for event in events)
    redacted = original
    credential_count = 0
    for credential in credential_values:
        if not credential:
            continue
        count = redacted.count(credential)
        credential_count += count
        if count:
            redacted = redacted.replace(credential, "[REDACTED_CREDENTIAL]")
    hidden_seed_count = len(find_seed_id_leaks(redacted, hidden_seed_ids))
    redacted = redact_seed_id_tokens(redacted, hidden_seed_ids)
    return redacted, {
        DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH: {
            "credential_values_redacted": credential_count,
            "hidden_seed_tokens_redacted": hidden_seed_count,
        }
    }


def _assert_no_session_credential_redactions(
    report: Mapping[str, Mapping[str, int]],
) -> None:
    leaked_artifacts = sorted(
        artifact_name
        for artifact_name, counts in report.items()
        if counts.get("credential_values_redacted", 0) > 0
    )
    if leaked_artifacts:
        raise DeepAgentsCandidateHarnessError(
            category="hidden_seed_access",
            reason=(
                "Deep Agents session output contained configured credential values "
                f"and was redacted before persistence: {leaked_artifacts}"
            ),
            redaction_status="failed",
        )


def _assert_session_reads_stay_in_virtual_workspace(
    events: Sequence[Mapping[str, Any]],
) -> None:
    violations: list[str] = []
    for event in events:
        operation = str(event.get("operation") or event.get("tool") or "").lower()
        if operation not in {"read", "read_file"}:
            nested = event.get("part")
            if isinstance(nested, Mapping):
                operation = str(nested.get("tool") or "").lower()
        if operation not in {"read", "read_file"}:
            continue
        status = str(event.get("status") or event.get("state", {}).get("status") or "")
        if status == "error":
            continue
        path = _session_event_path(event)
        if path is None:
            continue
        if path.startswith("/task/") or path.startswith("/workspace/"):
            continue
        violations.append(path)
    if violations:
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason=(
                "Deep Agents attempted non-allowlisted read outside the controlled "
                f"virtual workspace: {', '.join(sorted(set(violations))[:5])}"
            ),
        )


def _session_event_path(event: Mapping[str, Any]) -> str | None:
    for key in ("path", "file_path", "filePath"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    state = event.get("state")
    if isinstance(state, Mapping):
        raw_input = state.get("input")
        if isinstance(raw_input, Mapping):
            for key in ("path", "file_path", "filePath"):
                value = raw_input.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    part = event.get("part")
    if isinstance(part, Mapping):
        return _session_event_path(part)
    return None


def _scan_structured_artifact(
    payload: Mapping[str, Any],
    *,
    hidden_seed_ids: Sequence[int],
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(payload, hidden_seed_ids)
    if leaked:
        raise DeepAgentsCandidateHarnessError(
            category="hidden_seed_access",
            reason=f"{artifact_name} contains hidden seed IDs",
            redaction_status="failed",
        )
    _assert_no_forbidden_strings(
        json.dumps(payload, sort_keys=True),
        credential_values=credential_values,
        artifact_name=artifact_name,
    )


def _scan_text(
    text: str,
    *,
    hidden_seed_ids: Sequence[int],
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(text, hidden_seed_ids)
    if leaked:
        raise DeepAgentsCandidateHarnessError(
            category="hidden_seed_access",
            reason=f"{artifact_name} contains hidden seed IDs",
            redaction_status="failed",
        )
    _assert_no_forbidden_strings(
        text,
        credential_values=credential_values,
        artifact_name=artifact_name,
    )


def _assert_no_forbidden_strings(
    text: str,
    *,
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    for value in credential_values:
        if value and value in text:
            raise DeepAgentsCandidateHarnessError(
                category="hidden_seed_access",
                reason=f"{artifact_name} contains a configured credential value",
                redaction_status="failed",
            )


def _source_diff_hash(
    *,
    task_packet: CodingTaskPacket,
    candidate_source: str,
    metadata_source: str,
) -> str:
    payload = {
        "task_packet_hash": task_packet.task_packet_hash,
        "prompt_hash": task_packet.prompt_hash,
        "candidate_module_hash": _sha256_text(candidate_source),
        "candidate_metadata_hash": _sha256_text(metadata_source),
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _output_summary_contract_hash(
    *,
    manifest: CandidateHarnessManifest,
    accepted_paths: Sequence[str],
    session_text: str,
) -> str:
    payload = {
        "output_summary_id": f"{manifest.manifest_id}_outputs",
        "task_packet_id": manifest.task_packet_id,
        "prompt_hash": manifest.prompt_hash,
        "input_artifact_hashes": manifest.input_artifact_hashes,
        "coding_agent_profile": RUNTIME_NEUTRAL_CODING_PROFILE,
        "run_dir": manifest.run_dir,
        "workspace_path": manifest.workspace_path,
        "timeout_sec": manifest.timeout_sec,
        "command_template_hash": manifest.command_template_hash,
        "redaction_status": "passed",
        "candidate_module_path": manifest.required_outputs["candidate_module"],
        "candidate_metadata_path": manifest.required_outputs["candidate_metadata"],
        "run_log_path": manifest.required_outputs["run_log"],
        "file_hash_manifest_path": manifest.required_outputs["file_hash_manifest"],
        "candidate_session_output_reference": DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH,
        "candidate_session_output_hash": _sha256_text(session_text),
        "validation_intent": manifest.validation_intent,
        "accepted_output_paths": list(accepted_paths),
        "candidate_harness_runtime": "deep_agents",
        "agent_runtime": "deep_agents",
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _candidate_credential_values(workflow_config_path: Path) -> tuple[str, ...]:
    try:
        from .deep_agents_graphs import load_deep_agents_workflow_config

        workflow = load_deep_agents_workflow_config(workflow_config_path)
        names = [
            profile.credential_env
            for profile in workflow.llms.values()
            if profile.credential_env is not None
        ]
    except Exception:
        names = ["inf_key"]
    values = [os.environ[name] for name in sorted(set(names)) if os.environ.get(name)]
    return tuple(values)


def _normalize_relative_path(path: str, field_name: str) -> str:
    pure = PurePosixPath(path.replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or not str(pure):
        raise DeepAgentsCandidateHarnessError(
            category="forbidden_side_effect",
            reason=f"{field_name} must be a relative workspace path",
        )
    return pure.as_posix()


def _validate_relative_output_path(path: str, field_name: str) -> None:
    _normalize_relative_path(path, field_name)


def _relative_path(path: str) -> Path:
    return Path(*PurePosixPath(_normalize_relative_path(path, "workspace path")).parts)


def _snapshot_source_tree(
    root: Path,
    *,
    excluded_roots: Sequence[Path],
) -> dict[str, str]:
    resolved_excluded = tuple(path.resolve() for path in excluded_roots)
    snapshot: dict[str, str] = {}
    if not root.exists():
        return snapshot
    for path in root.rglob("*"):
        if _should_skip_source_path(path, root, resolved_excluded):
            continue
        relative = _posix_rel(path, root)
        if path.is_symlink():
            snapshot[relative] = f"symlink:{os.readlink(path)}"
        elif path.is_file():
            snapshot[relative] = _sha256_file(path)
    return snapshot


def _should_skip_source_path(path: Path, root: Path, excluded_roots: Sequence[Path]) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    if any(part in _SOURCE_TREE_SKIP_NAMES for part in relative.parts):
        return True
    resolved = path.resolve()
    return any(_is_relative_to(resolved, excluded) for excluded in excluded_roots)


def _assert_source_tree_unchanged(
    before: Mapping[str, str],
    after: Mapping[str, str],
) -> None:
    if before == after:
        return
    before_keys = set(before)
    after_keys = set(after)
    added = sorted(after_keys - before_keys)
    deleted = sorted(before_keys - after_keys)
    modified = sorted(key for key in before_keys & after_keys if before[key] != after[key])
    details = {
        "added": added[:5],
        "deleted": deleted[:5],
        "modified": modified[:5],
    }
    raise DeepAgentsCandidateHarnessError(
        category="forbidden_side_effect",
        reason=(
            f"Deep Agents candidate harness changed repo files outside workspace/run_dir: {details}"
        ),
    )


def _posix_rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _validation_summary(exc: ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc)}
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", exc))
    return f"{location}: {message}" if location else message


__all__ = [
    "DEEP_AGENTS_CANDIDATE_RUN_MESSAGE",
    "DEEP_AGENTS_CANDIDATE_SESSION_OUTPUT_PATH",
    "DEFAULT_DEEP_AGENTS_CANDIDATE_WORKFLOW_CONFIG",
    "DeepAgentsCandidateHarness",
    "DeepAgentsCandidateHarnessConfig",
    "DeepAgentsCandidateHarnessError",
    "deep_agents_candidate_command_template_hash",
    "run_deep_agents_candidate_harness",
]
