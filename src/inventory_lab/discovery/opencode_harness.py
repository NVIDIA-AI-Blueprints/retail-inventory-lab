"""Repo-owned OpenCode candidate harness.

The harness is an orchestration boundary. It prepares and validates
candidate-local artifacts only; it does not define simulator transitions,
feasibility, rewards, costs, KPIs, baselines, seeds, or promotion evidence.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pprint
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, get_args

from pydantic import ValidationError

from inventory_lab.config.discovery import DiscoveryCandidateConfig

from .artifacts import read_json_artifact, write_json_artifact
from .candidate_workspace_contract import (
    CANDIDATE_FILE_HASH_MANIFEST_PATH as OPENCODE_FILE_HASH_MANIFEST_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_METADATA_PATH as OPENCODE_CANDIDATE_METADATA_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_METADATA_TEMPLATE_PATH as OPENCODE_METADATA_TEMPLATE_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_MODULE_PATH as OPENCODE_CANDIDATE_MODULE_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_NOTES_PATH as OPENCODE_NOTES_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_PROMPT_PATH as OPENCODE_PROMPT_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_RUN_LOG_PATH as OPENCODE_RUN_LOG_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_SESSION_OUTPUT_PATH as OPENCODE_SESSION_OUTPUT_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_STDERR_PATH as OPENCODE_STDERR_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_TASK_PACKET_PATH as OPENCODE_TASK_PACKET_PATH,
)
from .candidate_workspace_contract import (
    CANDIDATE_WORKSPACE_CONFIG_PATH as OPENCODE_PROJECT_CONFIG_PATH,
)
from .candidate_workspace_contract import (
    evaluation_plan_requires_runtime_hot_path_contract,
    forbidden_candidate_workspace_prompt_path_references,
    missing_candidate_workspace_prompt_contract_tokens,
)
from .constants import (
    OPENCODE_REQUIRED_CODING_PROFILE,
    RUNTIME_HOT_PATH_CONTRACT_FIELD,
    RUNTIME_HOT_PATH_REQUIRED_FIELDS,
    TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD,
    TS1_NEURAL_POLICY_REPRESENTATIONS,
    TS1_NEURAL_REQUIRED_FIELDS,
)
from .models import (
    CandidateImplementationProvenance,
    CandidateMetadata,
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    FailureCategory,
    NatRedactionStatus,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
    OpenCodeRunStatus,
    RuntimeHotPathContract,
    Ts1NeuralImplementationContract,
)
from .seed_visibility import find_seed_id_leaks, redact_seed_id_tokens
from .static_scan import scan_candidate_file

OPENCODE_RUN_MESSAGE = (
    f"Implement the candidate using {OPENCODE_PROMPT_PATH} plus the workspace "
    f"{OPENCODE_TASK_PACKET_PATH} and {OPENCODE_METADATA_TEMPLATE_PATH} contracts. "
    "Write only the allowlisted candidate-local output files."
)

_DEFAULT_ENV_ALLOWLIST = ("PATH",)
_DEFAULT_SAFE_MODE_FLAGS = ("--pure",)
_DANGEROUS_OPENCODE_FLAGS = frozenset(
    {
        "--allow-all",
        "--dangerously-skip-permissions",
        "--disable-permissions",
        "--no-sandbox",
        "--permission-mode=acceptEdits",
        "--permission-mode=bypassPermissions",
        "--trust-all-tools",
    }
)
_DENIED_OPENCODE_PERMISSIONS = frozenset(
    {
        "bash",
        "codesearch",
        "doom_loop",
        "external_directory",
        "lsp",
        "question",
        "skill",
        "task",
        "todowrite",
        "webfetch",
        "websearch",
    }
)
_AGENT_PROFILE_METADATA_MARKERS = ("gpt-", "openai", "nvidia", "nemotron")
_SOURCE_TREE_SKIP_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".opencode-home",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
    }
)
_CANDIDATE_INVISIBLE_REPO_READ_DENY_PATTERNS = (
    ".claude/**",
    ".cursor/**",
    ".git/**",
    "AGENTS.md",
    "CLAUDE.md",
    "PLAN.md",
    "README.md",
    "configs/**",
    "contract-review.md",
    "docs/**",
    "pyproject.toml",
    "scripts/**",
    "src/**",
    "tests/**",
    "uv.lock",
)
_FAILURE_CATEGORIES = set(get_args(FailureCategory))


@dataclass(frozen=True)
class OpenCodeOutputLimits:
    """Size caps for files accepted from the controlled workspace."""

    max_file_bytes: int = 1_000_000
    max_total_bytes: int = 5_000_000
    max_file_count: int = 16
    memory_budget_bytes: int | None = None


@dataclass(frozen=True)
class OpenCodeHarnessConfig:
    """Runtime settings for one OpenCode harness attempt."""

    opencode_executable: str = "opencode"
    coding_agent_profile: str = OPENCODE_REQUIRED_CODING_PROFILE
    env_allowlist: tuple[str, ...] = _DEFAULT_ENV_ALLOWLIST
    credential_env_var: str | None = "inf_key"
    credential_env_file: Path | None = Path(".env")
    opencode_home: Path | None = None
    safe_mode_flags: tuple[str, ...] = _DEFAULT_SAFE_MODE_FLAGS
    output_limits: OpenCodeOutputLimits = field(default_factory=OpenCodeOutputLimits)


@dataclass(frozen=True)
class OpenCodeProcessResult:
    """Exit metadata from an OpenCode subprocess runner."""

    exit_code: int | None
    timeout_exceeded: bool = False


class OpenCodeProcessRunner(Protocol):
    """Protocol for real or fake OpenCode process execution."""

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> OpenCodeProcessResult:
        """Run OpenCode and write stdout/stderr to the supplied files."""


class SubprocessOpenCodeProcessRunner:
    """Default process runner using ``subprocess.run`` with ``shell=False``."""

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> OpenCodeProcessResult:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
            try:
                completed = subprocess.run(
                    list(argv),
                    cwd=cwd,
                    env=dict(env),
                    timeout=timeout_sec,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    check=False,
                    shell=False,
                )
            except subprocess.TimeoutExpired:
                return OpenCodeProcessResult(exit_code=None, timeout_exceeded=True)
        return OpenCodeProcessResult(exit_code=completed.returncode, timeout_exceeded=False)


@dataclass(frozen=True)
class OpenCodeHarnessResult:
    """Structured artifacts produced by the harness."""

    manifest: OpenCodeJobManifest
    run_record: OpenCodeRunRecord
    output_summary: CandidateWorkspaceOutputSummary | None
    manifest_path: Path | None = None
    run_record_path: Path | None = None
    output_summary_path: Path | None = None
    accepted_artifact_dir: Path | None = None


class OpenCodeHarnessError(ValueError):
    """Internal fail-closed harness error mapped to an OpenCode run record."""

    def __init__(
        self,
        *,
        category: FailureCategory,
        reason: str,
        status: OpenCodeRunStatus = "rejected",
        redaction_status: NatRedactionStatus = "passed",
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


def run_opencode_job(
    *,
    manifest_path: Path,
    task_packet_path: Path,
    prompt_path: Path,
    hidden_seed_ids: Iterable[int],
    repo_root: Path | None = None,
    runtime_config: OpenCodeHarnessConfig | None = None,
    runner: OpenCodeProcessRunner | None = None,
    scaffold_files: Mapping[str, str] | None = None,
) -> OpenCodeHarnessResult:
    """Read an OpenCode job manifest and execute it through the local harness."""
    manifest = read_json_artifact(manifest_path, OpenCodeJobManifest)
    task_packet = read_json_artifact(task_packet_path, CodingTaskPacket)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    return run_opencode_harness(
        manifest=manifest,
        task_packet=task_packet,
        prompt_text=prompt_text,
        hidden_seed_ids=hidden_seed_ids,
        repo_root=repo_root,
        runtime_config=runtime_config,
        runner=runner,
        scaffold_files=scaffold_files,
        manifest_path=manifest_path,
    )


def run_opencode_harness(
    *,
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
    prompt_text: str,
    hidden_seed_ids: Iterable[int],
    repo_root: Path | None = None,
    runtime_config: OpenCodeHarnessConfig | None = None,
    runner: OpenCodeProcessRunner | None = None,
    scaffold_files: Mapping[str, str] | None = None,
    manifest_path: Path | None = None,
) -> OpenCodeHarnessResult:
    """Execute one OpenCode harness attempt from validated inputs."""
    config = runtime_config or OpenCodeHarnessConfig()
    process_runner = runner or SubprocessOpenCodeProcessRunner()
    root = (repo_root or Path.cwd()).resolve()
    run_dir = _resolve_under_root(root, manifest.run_dir)
    workspace_path = _resolve_under_root(root, manifest.workspace_path)
    session_path = workspace_path / Path(OPENCODE_SESSION_OUTPUT_PATH)
    stderr_path = workspace_path / Path(OPENCODE_STDERR_PATH)
    run_log_path = workspace_path / _relative_path(manifest.required_outputs["run_log"])
    hash_manifest_path = workspace_path / _relative_path(
        manifest.required_outputs["file_hash_manifest"]
    )
    started_at = _now()
    output_summary: CandidateWorkspaceOutputSummary | None = None
    accepted_artifact_dir: Path | None = None
    result: OpenCodeProcessResult | None = None

    try:
        _validate_runtime_config(config)
        _validate_manifest_task_pair(
            manifest,
            task_packet,
            run_dir,
            workspace_path,
            config,
        )
        _validate_prompt_text_contract(
            prompt_text,
            require_runtime_hot_path=evaluation_plan_requires_runtime_hot_path_contract(
                task_packet.evaluation_plan
            ),
            require_ts1_neural_contract=(
                TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD in task_packet.candidate_api_contract
            ),
        )
        env, credential_values = _build_opencode_env(
            config,
            run_dir,
            root,
            workspace_path=workspace_path,
        )
        workspace_path.mkdir(parents=True, exist_ok=True)
        _materialize_workspace_inputs(
            manifest=manifest,
            task_packet=task_packet,
            prompt_text=prompt_text,
            workspace_path=workspace_path,
            repo_root=root,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            credential_env_var=config.credential_env_var,
            scaffold_files=scaffold_files or {},
        )
        immutable_input_hashes = _workspace_input_hashes(manifest, workspace_path)
        before_tree = _snapshot_source_tree(root, excluded_roots=(run_dir, workspace_path))
        argv = build_opencode_argv(config, workspace_path)

        result = process_runner.run(
            argv,
            cwd=workspace_path,
            env=env,
            timeout_sec=manifest.timeout_sec,
            stdout_path=session_path,
            stderr_path=stderr_path,
        )
        process_output_redaction = _redact_process_output_files(
            {
                OPENCODE_SESSION_OUTPUT_PATH: session_path,
                OPENCODE_STDERR_PATH: stderr_path,
            },
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
        )
        _write_run_log(
            run_log_path,
            argv=argv,
            exit_code=result.exit_code,
            timeout_exceeded=result.timeout_exceeded,
            safe_mode_flags=config.safe_mode_flags,
            process_output_redaction=process_output_redaction,
        )
        _assert_no_forbidden_strings_in_file(
            run_log_path,
            credential_values=credential_values,
            artifact_name="run log",
        )
        _assert_no_process_output_credential_redactions(process_output_redaction)
        _assert_session_reads_stay_in_workspace(session_path, workspace_path)
        after_tree = _snapshot_source_tree(root, excluded_roots=(run_dir, workspace_path))
        _assert_source_tree_unchanged(before_tree, after_tree)

        if result.timeout_exceeded:
            raise OpenCodeHarnessError(
                category="timeout",
                reason="OpenCode exceeded the configured timeout",
                status="timeout",
                exit_code=result.exit_code,
                timeout_exceeded=True,
            )

        candidate_path = workspace_path / _relative_path(
            manifest.required_outputs["candidate_module"]
        )
        if result.exit_code != 0 and not candidate_path.exists():
            raise OpenCodeHarnessError(
                category="import_failed",
                reason="OpenCode exited non-zero without producing a candidate artifact",
                status="failed",
                exit_code=result.exit_code,
            )
        if result.exit_code != 0:
            raise OpenCodeHarnessError(
                category="static_check_failed",
                reason="OpenCode exited non-zero",
                status="failed",
                exit_code=result.exit_code,
            )

        _assert_workspace_boundary(
            manifest=manifest,
            workspace_path=workspace_path,
            immutable_input_hashes=immutable_input_hashes,
        )
        candidate_metadata = _validate_candidate_outputs(
            manifest=manifest,
            task_packet=task_packet,
            workspace_path=workspace_path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
        )
        _apply_pending_implementation_provenance(
            manifest=manifest,
            task_packet=task_packet,
            workspace_path=workspace_path,
            candidate_metadata=candidate_metadata,
            session_path=session_path,
        )
        _validate_candidate_outputs(
            manifest=manifest,
            task_packet=task_packet,
            workspace_path=workspace_path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
        )
        accepted_paths = _accepted_output_paths(manifest, workspace_path)
        _scan_workspace_accepted_artifacts(
            accepted_paths,
            workspace_path=workspace_path,
            session_path=session_path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
        )
        output_hashes = _hash_accepted_outputs(
            accepted_paths,
            workspace_path=workspace_path,
            session_path=session_path,
            hash_manifest_path=hash_manifest_path,
            limits=config.output_limits,
        )
        _write_file_hash_manifest(
            hash_manifest_path,
            output_hashes=output_hashes,
            session_output_reference=OPENCODE_SESSION_OUTPUT_PATH,
            session_output_hash=_sha256_file(session_path),
        )
        output_hashes[_posix_rel(hash_manifest_path, workspace_path)] = _sha256_file(
            hash_manifest_path
        )
        _assert_no_forbidden_strings_in_file(
            hash_manifest_path,
            credential_values=credential_values,
            artifact_name="file hash manifest",
        )
        accepted_paths = sorted(output_hashes)
        accepted_artifact_dir = _copy_accepted_outputs(
            manifest=manifest,
            task_packet=task_packet,
            workspace_path=workspace_path,
            run_dir=run_dir,
            accepted_paths=accepted_paths,
        )
        output_summary = _output_summary(
            manifest=manifest,
            accepted_paths=accepted_paths,
            output_hashes=output_hashes,
            session_path=session_path,
            workspace_path=workspace_path,
        )
        _scan_structured_artifact(
            output_summary.model_dump(mode="json"),
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name="workspace output summary",
        )
        finalized_manifest = manifest.model_copy(
            update={"output_hashes": output_hashes, "redaction_status": "passed"}
        )
        _scan_structured_artifact(
            finalized_manifest.model_dump(mode="json"),
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name="OpenCode job manifest",
        )
        _scan_copied_artifacts(
            accepted_artifact_dir,
            accepted_paths=accepted_paths,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
        )
        manifest = finalized_manifest
        run_record = _run_record(
            manifest=manifest,
            session_path=session_path,
            started_at=started_at,
            status="succeeded",
            redaction_status="passed",
            exit_code=0,
            timeout_exceeded=False,
            output_summary=output_summary,
        )
        _scan_structured_artifact(
            run_record.model_dump(mode="json"),
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name="OpenCode run record",
        )
    except OpenCodeHarnessError as exc:
        _ensure_failure_files(
            session_path=session_path,
            run_log_path=run_log_path,
            hash_manifest_path=hash_manifest_path,
            reason=exc.reason,
        )
        run_record = _run_record(
            manifest=manifest,
            session_path=session_path,
            started_at=started_at,
            status=exc.status,
            redaction_status=exc.redaction_status,
            exit_code=exc.exit_code if exc.exit_code is not None else _exit_code(result),
            timeout_exceeded=exc.timeout_exceeded,
            output_summary=None,
            failure_category=exc.category,
            failure_reason=exc.reason,
        )

    run_record_path = _write_run_record(run_dir, run_record, hidden_seed_ids=hidden_seed_ids)
    output_summary_path = (
        _write_output_summary(run_dir, output_summary, hidden_seed_ids=hidden_seed_ids)
        if output_summary is not None
        else None
    )
    if manifest_path is not None:
        write_json_artifact(
            manifest_path,
            manifest,
            hidden_seed_ids=hidden_seed_ids,
            scan_for_seed_leaks=True,
        )

    return OpenCodeHarnessResult(
        manifest=manifest,
        run_record=run_record,
        output_summary=output_summary,
        manifest_path=manifest_path,
        run_record_path=run_record_path,
        output_summary_path=output_summary_path,
        accepted_artifact_dir=accepted_artifact_dir,
    )


def build_opencode_argv(config: OpenCodeHarnessConfig, workspace_path: Path) -> list[str]:
    """Return the fixed OpenCode command shape for the harness."""
    return [
        config.opencode_executable,
        "run",
        "--model",
        config.coding_agent_profile,
        "--dir",
        str(workspace_path),
        "--format",
        "json",
        *config.safe_mode_flags,
        OPENCODE_RUN_MESSAGE,
        "--file",
        OPENCODE_PROMPT_PATH,
    ]


def opencode_command_template_hash(config: OpenCodeHarnessConfig | None = None) -> str:
    """Hash the OpenCode command template with the workspace path redacted."""
    resolved = config or OpenCodeHarnessConfig()
    template = [
        resolved.opencode_executable,
        "run",
        "--model",
        resolved.coding_agent_profile,
        "--dir",
        "<workspace>",
        "--format",
        "json",
        *resolved.safe_mode_flags,
        OPENCODE_RUN_MESSAGE,
        "--file",
        OPENCODE_PROMPT_PATH,
    ]
    return _sha256_text(json.dumps(template, separators=(",", ":"), sort_keys=True))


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
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate workspace prompt artifact missing required implementation "
                f"contract token(s): {missing}"
            ),
        )
    forbidden_paths = forbidden_candidate_workspace_prompt_path_references(prompt_text)
    if forbidden_paths:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate workspace prompt artifact references candidate-invisible run-dir "
                "artifact path(s); prompts may instruct reads only from the "
                "controlled workspace contract files. Forbidden path references: "
                f"{forbidden_paths}"
            ),
        )


def _validate_runtime_config(config: OpenCodeHarnessConfig) -> None:
    if config.coding_agent_profile != OPENCODE_REQUIRED_CODING_PROFILE:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="runtime config used an unsupported OpenCode coding profile",
        )
    if not config.opencode_executable.strip():
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="opencode executable must not be empty",
        )
    if not config.safe_mode_flags:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason="OpenCode safe-mode flags must not be empty",
        )
    if "--pure" not in config.safe_mode_flags:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason="OpenCode safe-mode flags must include --pure to disable external plugins",
        )
    duplicate_flags = sorted(
        flag for flag in set(config.safe_mode_flags) if config.safe_mode_flags.count(flag) > 1
    )
    if duplicate_flags:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason=f"OpenCode safe-mode flags must not contain duplicates: {duplicate_flags}",
        )
    malformed_flags = sorted(flag for flag in config.safe_mode_flags if not flag.startswith("--"))
    if malformed_flags:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason=f"OpenCode safe-mode flags must be CLI flags: {malformed_flags}",
        )
    dangerous = sorted(set(config.safe_mode_flags).intersection(_DANGEROUS_OPENCODE_FLAGS))
    if dangerous:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason=f"dangerous OpenCode flag(s) are forbidden: {dangerous}",
        )
    if config.output_limits.max_file_bytes <= 0:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="max_file_bytes must be positive",
        )
    if config.output_limits.max_total_bytes <= 0:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="max_total_bytes must be positive",
        )
    if config.output_limits.max_file_count <= 0:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="max_file_count must be positive",
        )


def _validate_manifest_task_pair(
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
    run_dir: Path,
    workspace_path: Path,
    config: OpenCodeHarnessConfig,
) -> None:
    if manifest.task_packet_id != task_packet.task_packet_id:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="OpenCode manifest task_packet_id does not match the task packet",
        )
    if manifest.prompt_hash != task_packet.prompt_hash:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="OpenCode manifest prompt_hash does not match the task packet",
        )
    _validate_task_packet_context_contracts(task_packet)
    if manifest.coding_agent_profile != OPENCODE_REQUIRED_CODING_PROFILE:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="OpenCode manifest used an unsupported coding profile",
        )
    expected_command_hash = opencode_command_template_hash(config)
    if manifest.command_template_hash != expected_command_hash:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="OpenCode manifest command_template_hash does not match runtime config",
        )
    _validate_task_packet_workspace_output_contract(manifest, task_packet)
    expected_workspace = run_dir / "opencode" / task_packet.task_packet_id
    if workspace_path.resolve() != expected_workspace.resolve():
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason="OpenCode workspace_path must equal <run_dir>/opencode/<task_packet_id>",
        )


def _validate_task_packet_context_contracts(task_packet: CodingTaskPacket) -> None:
    context_ref = task_packet.context_pack_ref
    context_hash = context_ref.get("context_pack_hash") if context_ref else None
    if not isinstance(context_hash, str) or not context_hash.strip():
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket is missing a context_pack_ref.context_pack_hash",
        )
    context_artifact_id = context_ref.get("context_pack_artifact_id")
    if not isinstance(context_artifact_id, str) or not context_artifact_id.strip():
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket is missing a context_pack_ref.context_pack_artifact_id",
        )
    recorded_context_hash = task_packet.input_artifact_hashes.get(context_artifact_id.strip())
    if recorded_context_hash != context_hash.strip():
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket input_artifact_hashes must cite the context pack hash",
        )
    if "task_packet" not in task_packet.budget_report:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket is missing a task_packet budget report",
        )
    task_budget = task_packet.budget_report["task_packet"]
    if task_budget.emitted_chars > task_budget.max_total_chars:
        raise OpenCodeHarnessError(
            category="memory_budget_exceeded",
            reason="CodingTaskPacket JSON exceeds the configured char budget",
        )
    if task_budget.max_bytes is not None and task_budget.emitted_bytes > task_budget.max_bytes:
        raise OpenCodeHarnessError(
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
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
) -> None:
    """Ensure task-packet instructions match the manifest workspace allowlist."""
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
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket expected_outputs.candidate_file must match the "
                f"candidate workspace required output {required_candidate!r}; got "
                f"{candidate_file!r}"
            ),
        )
    if metadata_file != required_metadata:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket expected_outputs.candidate_metadata_file must match "
                f"the candidate workspace required output {required_metadata!r}; got "
                f"{metadata_file!r}"
            ),
        )
    if required_candidate is None or "/" in PurePosixPath(required_candidate).as_posix():
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate module path must be a workspace-root file, "
                f"got {required_candidate!r}"
            ),
        )
    if required_metadata != OPENCODE_CANDIDATE_METADATA_PATH:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "Candidate metadata path must remain the canonical "
                f"workspace root path {OPENCODE_CANDIDATE_METADATA_PATH!r}"
            ),
        )
    for relative in (required_candidate, required_metadata):
        if relative not in manifest.allowed_output_paths:
            raise OpenCodeHarnessError(
                category="static_check_failed",
                reason=f"Candidate workspace required output is not allowlisted: {relative}",
            )


def _expected_output_path(
    expected_outputs: Mapping[str, Any],
    *keys: str,
) -> str | None:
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
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=f"CodingTaskPacket is missing contract ref for {name}",
        )
    digest = ref.get("hash")
    if digest != _stable_contract_hash(payload):
        raise OpenCodeHarnessError(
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
        raise OpenCodeHarnessError(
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
        raise OpenCodeHarnessError(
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
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                f"CodingTaskPacket evaluation_plan must include {RUNTIME_HOT_PATH_CONTRACT_FIELD}"
            ),
        )
    missing = sorted(set(RUNTIME_HOT_PATH_REQUIRED_FIELDS) - set(evaluation_contract))
    if missing:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(f"CodingTaskPacket runtime hot-path contract is missing field(s): {missing}"),
        )
    try:
        RuntimeHotPathContract.model_validate(evaluation_contract)
    except ValidationError as exc:
        raise OpenCodeHarnessError(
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
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket candidate_api_contract is missing "
                f"{TS1_NEURAL_IMPLEMENTATION_CONTRACT_FIELD}"
            ),
        )
    missing_fields = sorted(set(TS1_NEURAL_REQUIRED_FIELDS) - set(contract_payload))
    if missing_fields:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract is missing "
                f"field(s): {missing_fields}"
            ),
        )
    try:
        contract = Ts1NeuralImplementationContract.model_validate(contract_payload)
    except ValidationError as exc:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract is invalid: "
                f"{_validation_summary(exc)}"
            ),
        ) from exc

    if ".cursor/skills" in json.dumps(contract_payload, sort_keys=True, default=str):
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract must not expose "
                "repo-local skill paths"
            ),
        )
    if representation not in TS1_NEURAL_POLICY_REPRESENTATIONS:
        return
    if representation not in contract.policy_search_representations:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "CodingTaskPacket TS1 neural implementation contract does not cover "
                f"template representation {representation!r}"
            ),
        )
    if metadata_template.get("action_format") != contract.action_format:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=(
                "Neural candidate metadata_template must declare raw_representation "
                "for evaluator-owned action decoding"
            ),
        )
    if metadata_template.get("uses_observation") is not True:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="Neural candidate metadata_template must declare uses_observation=true",
        )
    if not metadata_template.get("action_decoder"):
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="Neural candidate metadata_template must declare evaluator-owned action_decoder",
        )
    feature_contract = metadata_template.get("feature_contract")
    if not isinstance(feature_contract, Mapping) or not feature_contract:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="Neural candidate metadata_template must declare feature_contract",
        )


def _required_candidate_action_shape(task_packet: CodingTaskPacket) -> str:
    action_shape = task_packet.candidate_api_contract.get("action_shape")
    if not isinstance(action_shape, str) or not action_shape.strip():
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="CodingTaskPacket candidate_api_contract must include action_shape",
        )
    return action_shape.strip()


def _reject_agent_profile_candidate_metadata(metadata: CandidateMetadata) -> None:
    for field_name in ("family", "representation", "policy_search_representation"):
        value = str(getattr(metadata, field_name)).strip().lower()
        if "/" in value or any(marker in value for marker in _AGENT_PROFILE_METADATA_MARKERS):
            raise OpenCodeHarnessError(
                category="static_check_failed",
                reason=(
                    "CodingTaskPacket candidate_metadata_template must describe an "
                    f"inventory candidate, not an agent/model profile in {field_name}={value!r}"
                ),
            )


def _materialize_workspace_inputs(
    *,
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
    prompt_text: str,
    workspace_path: Path,
    repo_root: Path,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
    credential_env_var: str | None,
    scaffold_files: Mapping[str, str],
) -> None:
    input_payloads: dict[str, str] = {
        OPENCODE_TASK_PACKET_PATH: json.dumps(
            task_packet.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        OPENCODE_PROMPT_PATH: prompt_text,
        OPENCODE_METADATA_TEMPLATE_PATH: json.dumps(
            task_packet.candidate_metadata_template,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        OPENCODE_PROJECT_CONFIG_PATH: _opencode_project_config(
            credential_env_var,
            workspace_path=workspace_path,
            repo_root=repo_root,
            readable_output_paths=manifest.allowed_output_paths,
        ),
    }
    for path, content in scaffold_files.items():
        _validate_relative_output_path(path, "scaffold_files")
        if path not in manifest.allowed_output_paths:
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason=f"scaffold file path is not allowlisted: {path}",
            )
        input_payloads[path] = content

    for path, content in input_payloads.items():
        _scan_text(
            content,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=path,
        )
    for path, content in input_payloads.items():
        destination = workspace_path / _relative_path(path)
        _assert_under_workspace(destination, workspace_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")


def _workspace_input_hashes(
    manifest: OpenCodeJobManifest,
    workspace_path: Path,
) -> dict[str, str]:
    mutable_paths = set(manifest.allowed_output_paths)
    hashes: dict[str, str] = {}
    for relative in (
        OPENCODE_TASK_PACKET_PATH,
        OPENCODE_PROMPT_PATH,
        OPENCODE_METADATA_TEMPLATE_PATH,
        OPENCODE_PROJECT_CONFIG_PATH,
    ):
        if relative not in mutable_paths:
            hashes[relative] = _sha256_file(workspace_path / _relative_path(relative))
    return hashes


def _opencode_project_config(
    credential_env_var: str | None,
    *,
    workspace_path: Path,
    repo_root: Path,
    readable_output_paths: Iterable[str] = (),
) -> str:
    model_id = OPENCODE_REQUIRED_CODING_PROFILE.split("/", 1)[1]
    resolved_credential_env_var = credential_env_var or "inf_key"
    payload = {
        "$schema": "https://opencode.ai/config.json",
        "enabled_providers": ["openai"],
        "provider": {
            "openai": {
                "models": {
                    model_id: {
                        "id": OPENCODE_REQUIRED_CODING_PROFILE,
                        "name": OPENCODE_REQUIRED_CODING_PROFILE,
                    }
                },
                "name": "NVIDIA Inference API",
                "npm": "@ai-sdk/openai-compatible",
                "options": {
                    "apiKey": f"{{env:{resolved_credential_env_var}}}",
                    "baseURL": "https://inference-api.nvidia.com/v1",
                },
            }
        },
        "permission": _opencode_permission_config(
            workspace_path,
            repo_root=repo_root,
            readable_output_paths=readable_output_paths,
        ),
        "mcp": {},
        "plugin": [],
        "share": "disabled",
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _opencode_permission_config(
    workspace_path: Path,
    *,
    repo_root: Path,
    readable_output_paths: Iterable[str] = (),
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "edit": "allow",
        "glob": "deny",
        "grep": "deny",
        "list": "deny",
        "read": _opencode_workspace_read_permissions(
            workspace_path,
            repo_root=repo_root,
            readable_output_paths=readable_output_paths,
        ),
    }
    for permission in sorted(_DENIED_OPENCODE_PERMISSIONS):
        config[permission] = "deny"
    return config


def _opencode_workspace_read_permissions(
    workspace_path: Path,
    *,
    repo_root: Path,
    readable_output_paths: Iterable[str] = (),
) -> dict[str, str]:
    """Allow OpenCode to read only the controlled workspace contract files."""
    readable_workspace_files = {
        OPENCODE_TASK_PACKET_PATH,
        OPENCODE_PROMPT_PATH,
        OPENCODE_METADATA_TEMPLATE_PATH,
        OPENCODE_PROJECT_CONFIG_PATH,
        OPENCODE_CANDIDATE_MODULE_PATH,
        OPENCODE_CANDIDATE_METADATA_PATH,
        OPENCODE_NOTES_PATH,
        OPENCODE_RUN_LOG_PATH,
        OPENCODE_FILE_HASH_MANIFEST_PATH,
    }
    readable_workspace_files.update(readable_output_paths)
    resolved_workspace = workspace_path.resolve()
    permissions = {
        "*.env": "deny",
        "*.env.*": "deny",
        "*.env.example": "deny",
    }
    permissions.update(_candidate_invisible_repo_read_denies(repo_root))
    for relative in sorted(readable_workspace_files):
        permissions[relative] = "allow"
        permissions[f"./{relative}"] = "allow"
        permissions[(resolved_workspace / _relative_path(relative)).as_posix()] = "allow"
    return permissions


def _candidate_invisible_repo_read_denies(repo_root: Path) -> dict[str, str]:
    resolved_repo = repo_root.resolve()
    permissions: dict[str, str] = {}
    for pattern in _CANDIDATE_INVISIBLE_REPO_READ_DENY_PATTERNS:
        permissions[pattern] = "deny"
        permissions[f"./{pattern}"] = "deny"
        permissions[(resolved_repo / pattern).as_posix()] = "deny"
    return permissions


def _build_opencode_env(
    config: OpenCodeHarnessConfig,
    run_dir: Path,
    root: Path,
    *,
    workspace_path: Path,
) -> tuple[dict[str, str], tuple[str, ...]]:
    allowlist = set(config.env_allowlist)
    if config.credential_env_var:
        allowlist.add(config.credential_env_var)
    env: dict[str, str] = {}
    for name in sorted(allowlist):
        if name == "HOME":
            continue
        value = os.environ.get(name)
        if value is not None:
            env[name] = value
    credential_value = _credential_value_from_env_or_file(config, env=env, root=root)
    if config.credential_env_var and credential_value:
        env[config.credential_env_var] = credential_value
    home = config.opencode_home or run_dir / "opencode_home"
    home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home)
    env["GIT_CEILING_DIRECTORIES"] = str(workspace_path.parent.resolve())
    credential_values = (credential_value,) if credential_value else ()
    return env, credential_values


def _credential_value_from_env_or_file(
    config: OpenCodeHarnessConfig,
    *,
    env: Mapping[str, str],
    root: Path,
) -> str | None:
    if config.credential_env_var is None:
        return None
    existing = env.get(config.credential_env_var)
    if existing:
        return existing
    env_file = _resolve_credential_env_file(root, config.credential_env_file)
    if env_file is None or not env_file.exists():
        return None
    return _load_dotenv_value(env_file, config.credential_env_var)


def _resolve_credential_env_file(root: Path, env_file: Path | None) -> Path | None:
    if env_file is None:
        return None
    return env_file if env_file.is_absolute() else root / env_file


def _load_dotenv_value(env_file: Path, name: str) -> str | None:
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        candidate_name, raw_value = line.split("=", 1)
        if candidate_name.strip() != name:
            continue
        value = raw_value.strip()
        if not value:
            return None
        if value[0] in {"'", '"'}:
            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = value.strip("'\"")
            else:
                value = str(parsed)
        return value
    return None


def _write_run_log(
    path: Path,
    *,
    argv: Sequence[str],
    exit_code: int | None,
    timeout_exceeded: bool,
    safe_mode_flags: Sequence[str],
    process_output_redaction: Mapping[str, Mapping[str, int]],
) -> None:
    payload = {
        "argv": list(argv),
        "exit_code": exit_code,
        "process_output_redaction": dict(process_output_redaction),
        "timeout_exceeded": timeout_exceeded,
        "safe_mode_flags": list(safe_mode_flags),
        "shell": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _assert_workspace_boundary(
    *,
    manifest: OpenCodeJobManifest,
    workspace_path: Path,
    immutable_input_hashes: Mapping[str, str],
) -> None:
    allowed = set(manifest.allowed_output_paths).union(
        {
            OPENCODE_TASK_PACKET_PATH,
            OPENCODE_PROMPT_PATH,
            OPENCODE_METADATA_TEMPLATE_PATH,
            OPENCODE_PROJECT_CONFIG_PATH,
            OPENCODE_SESSION_OUTPUT_PATH,
            OPENCODE_STDERR_PATH,
        }
    )
    for path in workspace_path.rglob("*"):
        relative = _posix_rel(path, workspace_path)
        if any(part in _SOURCE_TREE_SKIP_NAMES for part in PurePosixPath(relative).parts):
            continue
        _assert_not_symlink(path, workspace_path)
        if path.is_dir():
            continue
        if relative not in allowed:
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason=f"workspace file is not allowlisted: {relative}",
            )
    for relative, expected_hash in immutable_input_hashes.items():
        path = workspace_path / _relative_path(relative)
        if not path.exists() or _sha256_file(path) != expected_hash:
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason=f"workspace input was modified by OpenCode: {relative}",
            )


def _validate_candidate_outputs(
    *,
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
    workspace_path: Path,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
) -> CandidateMetadata:
    candidate_path = workspace_path / _relative_path(manifest.required_outputs["candidate_module"])
    metadata_path = workspace_path / _relative_path(manifest.required_outputs["candidate_metadata"])
    missing = [
        relative
        for relative, path in (
            (manifest.required_outputs["candidate_module"], candidate_path),
            (manifest.required_outputs["candidate_metadata"], metadata_path),
        )
        if not path.exists()
    ]
    if missing:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=f"OpenCode missing required output(s): {missing}",
        )
    for path in (candidate_path, metadata_path):
        _assert_not_symlink(path, workspace_path)
        _scan_text_file(
            path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=_posix_rel(path, workspace_path),
        )

    try:
        metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="candidate metadata is not valid JSON",
        ) from exc
    if not isinstance(metadata_payload, dict):
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason="candidate metadata must be a JSON object",
        )
    try:
        metadata = CandidateMetadata.model_validate(metadata_payload)
    except ValidationError as exc:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=f"candidate metadata is invalid: {_validation_summary(exc)}",
        ) from exc
    _validate_candidate_metadata_matches_task_packet(
        metadata_payload,
        task_packet=task_packet,
    )

    scan_config = _static_scan_config(metadata, task_packet)
    scan_result = scan_candidate_file(candidate_path, scan_config)
    if not scan_result.passed:
        category = (
            scan_result.findings[0].category if scan_result.findings else "static_check_failed"
        )
        raise OpenCodeHarnessError(
            category=category,
            reason=scan_result.failure_reason(),
        )
    return metadata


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
        raise OpenCodeHarnessError(
            category="semantic_drift",
            reason=(
                "candidate_metadata.json changed task-packet-owned contract field(s): "
                f"{mismatches}. OpenCode must preserve candidate_metadata_template "
                "for representation, action format, mechanism, lineage, imports, "
                "mutation scope, device, and preflight/execution budgets."
            ),
        )


def _apply_pending_implementation_provenance(
    *,
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
    workspace_path: Path,
    candidate_metadata: CandidateMetadata,
    session_path: Path,
) -> None:
    """Attach repo-owned candidate harness provenance before accepted output hashing."""
    candidate_path = workspace_path / _relative_path(manifest.required_outputs["candidate_module"])
    metadata_path = workspace_path / _relative_path(manifest.required_outputs["candidate_metadata"])
    metadata_payload = candidate_metadata.model_dump(mode="json")
    source_diff_hash = _source_diff_hash(
        task_packet=task_packet,
        candidate_path=candidate_path,
        metadata_path=metadata_path,
    )
    accepted_paths = [
        _posix_rel(path, workspace_path)
        for path in _accepted_output_paths(manifest, workspace_path)
    ]
    output_summary_hash = _output_summary_contract_hash(
        manifest=manifest,
        accepted_paths=accepted_paths,
        session_path=session_path,
    )
    provenance = CandidateImplementationProvenance(
        task_packet_hash=task_packet.task_packet_hash,
        prompt_hash=manifest.prompt_hash,
        source_diff_hash=source_diff_hash,
        output_summary_hash=output_summary_hash,
        review_status="blocked",
        accepted_rejected_reason="pending_deterministic_review",
        candidate_harness_manifest_path=(
            Path("opencode") / "jobs" / f"{manifest.manifest_id}.json"
        ).as_posix(),
        candidate_harness_run_record_path=(
            Path("opencode") / "runs" / f"{manifest.manifest_id}_run.json"
        ).as_posix(),
        candidate_workspace_output_summary_path=(
            Path("opencode") / "runs" / f"{manifest.manifest_id}_outputs.json"
        ).as_posix(),
    )
    metadata_payload["implementation_provenance"] = provenance.model_dump(mode="json")
    metadata_path.write_text(
        json.dumps(metadata_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_candidate_metadata_assignment(candidate_path, metadata_payload)


def _write_candidate_metadata_assignment(
    candidate_path: Path,
    metadata_payload: Mapping[str, Any],
) -> None:
    source = candidate_path.read_text(encoding="utf-8")
    assignment = f"CANDIDATE_METADATA = {pprint.pformat(dict(metadata_payload), sort_dicts=True)}\n"
    try:
        tree = ast.parse(source)
    except SyntaxError:
        candidate_path.write_text(f"{source.rstrip()}\n\n{assignment}", encoding="utf-8")
        return

    lines = source.splitlines(keepends=True)
    for node in getattr(tree, "body", []):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "CANDIDATE_METADATA"
            for target in node.targets
        ):
            continue
        start = node.lineno - 1
        end = getattr(node, "end_lineno", node.lineno)
        lines[start:end] = [assignment]
        candidate_path.write_text("".join(lines), encoding="utf-8")
        return

    candidate_path.write_text(f"{source.rstrip()}\n\n{assignment}", encoding="utf-8")


def _source_diff_hash(
    *,
    task_packet: CodingTaskPacket,
    candidate_path: Path,
    metadata_path: Path,
) -> str:
    payload = {
        "task_packet_hash": task_packet.task_packet_hash,
        "prompt_hash": task_packet.prompt_hash,
        "candidate_module_hash": _sha256_file(candidate_path),
        "candidate_metadata_hash": _sha256_file(metadata_path),
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _output_summary_contract_hash(
    *,
    manifest: OpenCodeJobManifest,
    accepted_paths: Sequence[str],
    session_path: Path,
) -> str:
    payload = {
        "output_summary_id": f"{manifest.manifest_id}_outputs",
        "task_packet_id": manifest.task_packet_id,
        "prompt_hash": manifest.prompt_hash,
        "input_artifact_hashes": manifest.input_artifact_hashes,
        "coding_agent_profile": manifest.coding_agent_profile,
        "run_dir": manifest.run_dir,
        "workspace_path": manifest.workspace_path,
        "timeout_sec": manifest.timeout_sec,
        "command_template_hash": manifest.command_template_hash,
        "redaction_status": "passed",
        "candidate_module_path": manifest.required_outputs["candidate_module"],
        "candidate_metadata_path": manifest.required_outputs["candidate_metadata"],
        "run_log_path": manifest.required_outputs["run_log"],
        "file_hash_manifest_path": manifest.required_outputs["file_hash_manifest"],
        "opencode_session_output_reference": OPENCODE_SESSION_OUTPUT_PATH,
        "opencode_session_output_hash": _sha256_file(session_path),
        "validation_intent": manifest.validation_intent,
        "accepted_output_paths": list(accepted_paths),
    }
    return _sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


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


def _accepted_output_paths(
    manifest: OpenCodeJobManifest,
    workspace_path: Path,
) -> list[Path]:
    existing: list[Path] = []
    for relative in sorted(manifest.allowed_output_paths):
        path = workspace_path / _relative_path(relative)
        if path.exists():
            _assert_not_symlink(path, workspace_path)
            existing.append(path)
    return existing


def _scan_workspace_accepted_artifacts(
    accepted_paths: Sequence[Path],
    *,
    workspace_path: Path,
    session_path: Path,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
) -> None:
    for path in accepted_paths:
        _scan_text_file(
            path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=_posix_rel(path, workspace_path),
        )
    if session_path.exists():
        _scan_text_file(
            session_path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=OPENCODE_SESSION_OUTPUT_PATH,
        )


def _redact_process_output_files(
    paths: Mapping[str, Path],
    *,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
) -> dict[str, dict[str, int]]:
    """Sanitize external process telemetry before it becomes durable provenance."""
    report: dict[str, dict[str, int]] = {}
    hidden = tuple(int(seed) for seed in hidden_seed_ids)
    for artifact_name, path in paths.items():
        if not path.exists():
            continue
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise OpenCodeHarnessError(
                category="static_check_failed",
                reason=f"{artifact_name} is not UTF-8 text",
            ) from exc
        redacted = original
        credential_count = 0
        for credential in credential_values:
            if not credential:
                continue
            count = redacted.count(credential)
            credential_count += count
            if count:
                redacted = redacted.replace(credential, "[REDACTED_CREDENTIAL]")
        hidden_seed_count = len(find_seed_id_leaks(redacted, hidden))
        redacted = redact_seed_id_tokens(redacted, hidden)
        if redacted != original:
            path.write_text(redacted, encoding="utf-8")
        report[artifact_name] = {
            "credential_values_redacted": credential_count,
            "hidden_seed_tokens_redacted": hidden_seed_count,
        }
    return report


def _assert_no_process_output_credential_redactions(
    report: Mapping[str, Mapping[str, int]],
) -> None:
    leaked_artifacts = sorted(
        artifact_name
        for artifact_name, counts in report.items()
        if counts.get("credential_values_redacted", 0) > 0
    )
    if leaked_artifacts:
        raise OpenCodeHarnessError(
            category="hidden_seed_access",
            reason=(
                "OpenCode process output contained configured credential values "
                f"and was redacted before persistence: {leaked_artifacts}"
            ),
            redaction_status="failed",
        )


def _assert_session_reads_stay_in_workspace(session_path: Path, workspace_path: Path) -> None:
    """Fail closed if OpenCode telemetry shows candidate-invisible reads."""
    if not session_path.exists():
        return
    resolved_workspace = workspace_path.resolve()
    violations: list[str] = []
    for raw_line in session_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "tool_use":
            continue
        part = event.get("part")
        if not isinstance(part, dict) or part.get("tool") != "read":
            continue
        state = part.get("state")
        if not isinstance(state, dict):
            continue
        if state.get("status") == "error":
            continue
        tool_input = state.get("input")
        if not isinstance(tool_input, dict):
            continue
        raw_path = tool_input.get("filePath")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        read_path = Path(raw_path)
        if not read_path.is_absolute():
            read_path = resolved_workspace / read_path
        resolved_read_path = read_path.resolve(strict=False)
        if resolved_read_path == resolved_workspace or resolved_read_path.is_relative_to(
            resolved_workspace
        ):
            continue
        violations.append(raw_path)
    if violations:
        examples = ", ".join(sorted(set(violations))[:5])
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason=(
                "OpenCode attempted non-allowlisted read outside the controlled "
                f"workspace: {examples}"
            ),
            status="rejected",
        )


def _hash_accepted_outputs(
    accepted_paths: Sequence[Path],
    *,
    workspace_path: Path,
    session_path: Path,
    hash_manifest_path: Path,
    limits: OpenCodeOutputLimits,
) -> dict[str, str]:
    if len(accepted_paths) > limits.max_file_count:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason="accepted output file count exceeds configured limit",
        )
    output_hashes: dict[str, str] = {}
    total_bytes = 0
    for path in accepted_paths:
        if path == hash_manifest_path:
            continue
        size = path.stat().st_size
        if size > limits.max_file_bytes:
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason=(
                    "accepted output exceeds per-file size limit: "
                    f"{_posix_rel(path, workspace_path)}"
                ),
            )
        total_bytes += size
        output_hashes[_posix_rel(path, workspace_path)] = _sha256_file(path)
    if session_path.exists():
        size = session_path.stat().st_size
        if size > limits.max_file_bytes:
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason="OpenCode session output exceeds per-file size limit",
            )
        total_bytes += size
    if total_bytes > limits.max_total_bytes:
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason="accepted output bytes exceed configured total limit",
        )
    if limits.memory_budget_bytes is not None and total_bytes > limits.memory_budget_bytes:
        raise OpenCodeHarnessError(
            category="memory_budget_exceeded",
            reason="accepted output bytes exceed configured memory budget",
        )
    return output_hashes


def _write_file_hash_manifest(
    path: Path,
    *,
    output_hashes: Mapping[str, str],
    session_output_reference: str,
    session_output_hash: str,
) -> None:
    payload = {
        "accepted_output_hashes": dict(sorted(output_hashes.items())),
        "opencode_session_output_hash": session_output_hash,
        "opencode_session_output_reference": session_output_reference,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _copy_accepted_outputs(
    *,
    manifest: OpenCodeJobManifest,
    task_packet: CodingTaskPacket,
    workspace_path: Path,
    run_dir: Path,
    accepted_paths: Sequence[str],
) -> Path:
    artifact_dir = run_dir / _relative_path(task_packet.artifact_output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    for relative in accepted_paths:
        source = workspace_path / _relative_path(relative)
        destination = artifact_dir / _relative_path(relative)
        _assert_not_symlink(source, workspace_path)
        if relative not in manifest.allowed_output_paths:
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason=f"cannot copy non-allowlisted output: {relative}",
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return artifact_dir


def _output_summary(
    *,
    manifest: OpenCodeJobManifest,
    accepted_paths: Sequence[str],
    output_hashes: Mapping[str, str],
    session_path: Path,
    workspace_path: Path,
) -> CandidateWorkspaceOutputSummary:
    return CandidateWorkspaceOutputSummary(
        output_summary_id=f"{manifest.manifest_id}_outputs",
        task_packet_id=manifest.task_packet_id,
        prompt_hash=manifest.prompt_hash,
        input_artifact_hashes=manifest.input_artifact_hashes,
        coding_agent_profile=manifest.coding_agent_profile,
        run_dir=manifest.run_dir,
        workspace_path=manifest.workspace_path,
        timeout_sec=manifest.timeout_sec,
        command_template_hash=manifest.command_template_hash,
        redaction_status="passed",
        candidate_module_path=manifest.required_outputs["candidate_module"],
        candidate_metadata_path=manifest.required_outputs["candidate_metadata"],
        run_log_path=manifest.required_outputs["run_log"],
        file_hash_manifest_path=manifest.required_outputs["file_hash_manifest"],
        opencode_session_output_reference=OPENCODE_SESSION_OUTPUT_PATH,
        opencode_session_output_hash=_sha256_file(session_path),
        validation_intent=manifest.validation_intent,
        accepted_output_paths=list(accepted_paths),
        output_hashes=dict(output_hashes),
    )


def _run_record(
    *,
    manifest: OpenCodeJobManifest,
    session_path: Path,
    started_at: str,
    status: OpenCodeRunStatus,
    redaction_status: NatRedactionStatus,
    exit_code: int | None,
    timeout_exceeded: bool,
    output_summary: CandidateWorkspaceOutputSummary | None,
    failure_category: FailureCategory | None = None,
    failure_reason: str | None = None,
) -> OpenCodeRunRecord:
    return OpenCodeRunRecord(
        run_record_id=f"{manifest.manifest_id}_run",
        manifest_id=manifest.manifest_id,
        task_packet_id=manifest.task_packet_id,
        prompt_hash=manifest.prompt_hash,
        input_artifact_hashes=manifest.input_artifact_hashes,
        coding_agent_profile=manifest.coding_agent_profile,
        run_dir=manifest.run_dir,
        workspace_path=manifest.workspace_path,
        timeout_sec=manifest.timeout_sec,
        command_template_hash=manifest.command_template_hash,
        redaction_status=redaction_status,
        status=status,
        started_at=started_at,
        completed_at=_now(),
        exit_code=exit_code,
        timeout_exceeded=timeout_exceeded,
        run_log_path=manifest.required_outputs["run_log"],
        file_hash_manifest_path=manifest.required_outputs["file_hash_manifest"],
        opencode_session_output_reference=OPENCODE_SESSION_OUTPUT_PATH,
        opencode_session_output_hash=_safe_file_hash(session_path),
        validation_intent=manifest.validation_intent,
        accepted_output_paths=(
            [] if output_summary is None else output_summary.accepted_output_paths
        ),
        output_hashes={} if output_summary is None else output_summary.output_hashes,
        output_summary=output_summary,
        failure_category=failure_category,
        failure_reason=failure_reason,
    )


def _write_run_record(
    run_dir: Path,
    run_record: OpenCodeRunRecord,
    *,
    hidden_seed_ids: Iterable[int],
) -> Path:
    return write_json_artifact(
        run_dir / "opencode" / "runs" / f"{run_record.run_record_id}.json",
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
        run_dir / "opencode" / "runs" / f"{output_summary.output_summary_id}.json",
        output_summary,
        hidden_seed_ids=hidden_seed_ids,
        scan_for_seed_leaks=True,
    )


def _ensure_failure_files(
    *,
    session_path: Path,
    run_log_path: Path,
    hash_manifest_path: Path,
    reason: str,
) -> None:
    for path, content in (
        (session_path, ""),
        (run_log_path, json.dumps({"failure_reason": reason}, indent=2, sort_keys=True) + "\n"),
        (hash_manifest_path, "{}\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(content, encoding="utf-8")


def _scan_structured_artifact(
    payload: Mapping[str, Any],
    *,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(payload, hidden_seed_ids)
    if leaked:
        raise OpenCodeHarnessError(
            category="hidden_seed_access",
            reason=f"{artifact_name} contains hidden seed IDs",
            redaction_status="failed",
        )
    text = json.dumps(payload, sort_keys=True)
    _assert_no_forbidden_strings(
        text,
        credential_values=credential_values,
        artifact_name=artifact_name,
    )


def _scan_text_file(
    path: Path,
    *,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=f"{artifact_name} is not UTF-8 text",
        ) from exc
    _scan_text(
        text,
        hidden_seed_ids=hidden_seed_ids,
        credential_values=credential_values,
        artifact_name=artifact_name,
    )


def _scan_text(
    text: str,
    *,
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    leaked = find_seed_id_leaks(text, hidden_seed_ids)
    if leaked:
        raise OpenCodeHarnessError(
            category="hidden_seed_access",
            reason=f"{artifact_name} contains hidden seed IDs",
            redaction_status="failed",
        )
    _assert_no_forbidden_strings(
        text,
        credential_values=credential_values,
        artifact_name=artifact_name,
    )


def _scan_copied_artifacts(
    artifact_dir: Path,
    *,
    accepted_paths: Sequence[str],
    hidden_seed_ids: Iterable[int],
    credential_values: Sequence[str],
) -> None:
    for relative in accepted_paths:
        path = artifact_dir / _relative_path(relative)
        _scan_text_file(
            path,
            hidden_seed_ids=hidden_seed_ids,
            credential_values=credential_values,
            artifact_name=f"copied artifact {relative}",
        )


def _assert_no_forbidden_strings_in_file(
    path: Path,
    *,
    credential_values: Sequence[str],
    artifact_name: str,
) -> None:
    if not path.exists():
        return
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise OpenCodeHarnessError(
            category="static_check_failed",
            reason=f"{artifact_name} is not UTF-8 text",
        ) from exc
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
            raise OpenCodeHarnessError(
                category="hidden_seed_access",
                reason=f"{artifact_name} contains a configured credential value",
                redaction_status="failed",
            )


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
    raise OpenCodeHarnessError(
        category="forbidden_side_effect",
        reason=f"OpenCode changed repo files outside workspace/run_dir: {details}",
    )


def _assert_not_symlink(path: Path, workspace_path: Path) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise OpenCodeHarnessError(
                category="forbidden_side_effect",
                reason=f"workspace output uses a symlink: {_posix_rel(path, workspace_path)}",
            )
        if current == workspace_path:
            return
        parent = current.parent
        if parent == current:
            return
        current = parent


def _assert_under_workspace(path: Path, workspace_path: Path) -> None:
    if not _is_relative_to(path.resolve(), workspace_path.resolve()):
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason=f"path escapes workspace: {path}",
        )


def _validate_relative_output_path(path: str, field_name: str) -> None:
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or not str(pure):
        raise OpenCodeHarnessError(
            category="forbidden_side_effect",
            reason=f"{field_name} must be a relative workspace path",
        )


def _relative_path(path: str) -> Path:
    _validate_relative_output_path(path, "workspace path")
    return Path(*PurePosixPath(path).parts)


def _resolve_under_root(root: Path, path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return root / candidate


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


def _safe_file_hash(path: Path) -> str:
    if path.exists():
        return _sha256_file(path)
    return _sha256_text("")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _exit_code(result: OpenCodeProcessResult | None) -> int | None:
    return None if result is None else result.exit_code


def _validation_summary(exc: ValidationError) -> str:
    first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": str(exc)}
    location = ".".join(str(part) for part in first.get("loc", ()))
    message = str(first.get("msg", exc))
    return f"{location}: {message}" if location else message


__all__ = [
    "OPENCODE_METADATA_TEMPLATE_PATH",
    "OPENCODE_PROJECT_CONFIG_PATH",
    "OPENCODE_PROMPT_PATH",
    "OPENCODE_REQUIRED_CODING_PROFILE",
    "OPENCODE_RUN_MESSAGE",
    "OPENCODE_SESSION_OUTPUT_PATH",
    "OPENCODE_STDERR_PATH",
    "OPENCODE_TASK_PACKET_PATH",
    "OpenCodeHarnessConfig",
    "OpenCodeHarnessError",
    "OpenCodeHarnessResult",
    "OpenCodeOutputLimits",
    "OpenCodeProcessResult",
    "OpenCodeProcessRunner",
    "SubprocessOpenCodeProcessRunner",
    "build_opencode_argv",
    "opencode_command_template_hash",
    "run_opencode_harness",
    "run_opencode_job",
]
