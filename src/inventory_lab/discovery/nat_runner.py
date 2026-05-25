"""Fail-closed runner boundary for mandatory NAT discovery workflows."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .models import (
    CandidateWorkspaceOutputSummary,
    CodingTaskPacket,
    NatTraceRecord,
    OpenCodeJobManifest,
    OpenCodeRunRecord,
)
from .nat_tools import (
    NAT_HIDDEN_SEED_IDS_ENV,
    NatWorkflowConfig,
    load_nat_workflow_config,
    nat_trace_log_path,
    validate_nat_permissions,
)
from .seed_visibility import find_seed_id_leaks, redact_seed_id_tokens


class NatWorkflowExecutionError(RuntimeError):
    """Raised when a required NAT workflow is unavailable or invalid."""


@dataclass(frozen=True)
class NatWorkflowExecutionResult:
    """Validated result of one live NAT workflow execution."""

    workflow_config_path: Path
    run_dir: Path
    output_artifact_ids: list[str]
    traces: list[NatTraceRecord]
    trace_path: Path


class NatWorkflowExecutorProtocol(Protocol):
    """Duck-typed executor seam used by tests and production command wrappers."""

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, Any] | None = None,
    ) -> NatWorkflowExecutionResult:
        """Execute a NAT workflow and return validated artifacts and traces."""
        ...


class NatWorkflowExecutor:
    """Execute a configured workflow through the NAT runtime and validate outputs.

    This boundary is intentionally strict. It does not synthesize agent artifacts
    and it treats missing NAT runtime, failed runtime execution, non-succeeded
    traces, missing required tool calls, failed redaction, or invalid artifacts
    as command failures.
    """

    def __init__(
        self,
        *,
        nat_command: str | None = None,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        credential_env_file: Path | None = Path(".env"),
    ) -> None:
        self.nat_command = nat_command or "nat"
        self.cwd = cwd
        self.env = env
        self.credential_env_file = credential_env_file

    def run(
        self,
        workflow_config_path: Path,
        *,
        run_dir: Path,
        input_artifact_ids: list[str],
        output_artifact_ids: list[str],
        proposed_command_or_task: str,
        hidden_seed_ids: list[int] | None = None,
        workflow_input: dict[str, Any] | None = None,
    ) -> NatWorkflowExecutionResult:
        config = load_nat_workflow_config(workflow_config_path)
        _validate_runtime_available(self.nat_command)
        _validate_workflow_inputs(
            config,
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_artifact_ids,
        )

        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "workflow_name": config.name,
            "workflow_purpose": config.purpose,
            "run_dir": str(run_dir),
            "input_artifact_ids": input_artifact_ids,
            "output_artifact_ids": output_artifact_ids,
            "proposed_command_or_task": proposed_command_or_task,
            "hidden_seed_ids_redacted": True,
            "inputs": workflow_input or {},
        }
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        env = _env_with_credentials_from_file(
            config,
            env=env,
            env_file=_resolve_credential_env_file(self.cwd, self.credential_env_file),
        )
        nat_env = {
            "INVENTORY_LAB_DISCOVERY_RUN_DIR": str(run_dir),
            "INVENTORY_LAB_NAT_INPUT": json.dumps(payload, sort_keys=True),
            "INVENTORY_LAB_NAT_OUTPUT_ARTIFACT_IDS": json.dumps(output_artifact_ids),
        }
        if hidden_seed_ids is not None:
            nat_env[NAT_HIDDEN_SEED_IDS_ENV] = json.dumps(hidden_seed_ids)
        env.update(nat_env)
        trace_start_index = _existing_trace_count(config, run_dir)
        native_config_path = materialize_native_nat_config(
            config,
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
        )
        command = [
            self.nat_command,
            "run",
            "--config_file",
            str(native_config_path),
            "--input",
            json.dumps(payload, sort_keys=True),
        ]
        completed = subprocess.run(
            command,
            cwd=self.cwd,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            stderr = completed.stderr.strip()
            stdout = completed.stdout.strip()
            details = _redact_hidden_seed_diagnostics(
                stderr or stdout or f"exit code {completed.returncode}",
                hidden_seed_ids or [],
            )
            raise NatWorkflowExecutionError(
                f"NAT workflow failed for {workflow_config_path}: {details}"
            )
        return collect_validated_nat_result(
            config,
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden_seed_ids or [],
            trace_start_index=trace_start_index,
        )


def collect_validated_nat_result(
    config: NatWorkflowConfig,
    *,
    workflow_config_path: Path,
    run_dir: Path,
    output_artifact_ids: list[str],
    hidden_seed_ids: list[int],
    trace_start_index: int = 0,
) -> NatWorkflowExecutionResult:
    """Read and validate NAT-produced traces and output artifacts."""
    store = DiscoveryArtifactStore(run_dir)
    trace_path = store.path_for(nat_trace_log_path(config))
    if not trace_path.exists():
        raise NatWorkflowExecutionError(
            f"NAT workflow {config.name} did not write required trace log: {trace_path}"
        )
    traces = store.read_jsonl(nat_trace_log_path(config), NatTraceRecord)
    if trace_start_index:
        traces = traces[trace_start_index:]
    _validate_required_traces(config, traces, output_artifact_ids=output_artifact_ids)
    _validate_output_artifacts(
        run_dir,
        purpose=config.purpose,
        output_artifact_ids=output_artifact_ids,
        hidden_seed_ids=hidden_seed_ids,
    )
    return NatWorkflowExecutionResult(
        workflow_config_path=workflow_config_path,
        run_dir=run_dir,
        output_artifact_ids=list(output_artifact_ids),
        traces=traces,
        trace_path=trace_path,
    )


def _existing_trace_count(config: NatWorkflowConfig, run_dir: Path) -> int:
    store = DiscoveryArtifactStore(run_dir)
    trace_path = store.path_for(nat_trace_log_path(config))
    if not trace_path.exists():
        return 0
    return sum(1 for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _resolve_credential_env_file(cwd: Path | None, env_file: Path | None) -> Path | None:
    if env_file is None:
        return None
    if env_file.is_absolute():
        return env_file
    return (cwd or Path.cwd()) / env_file


def _env_with_credentials_from_file(
    config: NatWorkflowConfig,
    *,
    env: dict[str, str],
    env_file: Path | None,
) -> dict[str, str]:
    if env_file is None:
        return env
    missing_names = sorted(
        {
            profile.credential_env
            for profile in config.llms.values()
            if profile.credential_env and not env.get(profile.credential_env)
        }
    )
    if not missing_names or not env_file.exists():
        return env
    loaded = _load_dotenv_values(env_file, missing_names)
    if not loaded:
        return env
    updated = dict(env)
    for name, value in loaded.items():
        if value:
            updated[name] = value
    return updated


def _load_dotenv_values(env_file: Path, names: list[str]) -> dict[str, str]:
    wanted = set(names)
    values: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        name, raw_value = line.split("=", 1)
        name = name.strip()
        if name not in wanted:
            continue
        value = raw_value.strip()
        if value and value[0] in {"'", '"'}:
            try:
                value = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                value = value.strip("'\"")
        values[name] = value
    return values


def nat_package_available() -> bool:
    """Return whether the NAT Python package and CLI entrypoint are visible."""
    return importlib.util.find_spec("nat") is not None and shutil.which("nat") is not None


def materialize_native_nat_config(
    config: NatWorkflowConfig,
    *,
    workflow_config_path: Path,
    run_dir: Path,
) -> Path:
    """Write a NAT-native runtime config for a validated inventory-lab workflow.

    The repository workflow YAML carries inventory-lab governance fields that the
    upstream NAT CLI does not accept. This bridge keeps that YAML as the source
    of truth and gives NAT only its native typed component schema.
    """
    native_config = {
        "functions": {
            function_name: {"_type": function_name} for function_name in sorted(config.functions)
        },
        "llms": {
            profile_name: _native_llm_config(profile)
            for profile_name, profile in sorted(config.llms.items())
        },
        "workflow": {
            "_type": "inventory_lab_discovery_workflow",
            "workflow_config_path": str(workflow_config_path.resolve()),
        },
    }
    native_config_dir = run_dir / "nat" / "runtime"
    native_config_dir.mkdir(parents=True, exist_ok=True)
    native_config_path = native_config_dir / f"{config.name}.yaml"
    native_config_path.write_text(
        yaml.safe_dump(native_config, sort_keys=False),
        encoding="utf-8",
    )
    return native_config_path


def _native_llm_config(profile: Any) -> dict[str, Any]:
    if profile.endpoint_class in {"nvidia_inference_api", "nim"}:
        native: dict[str, Any] = {
            "_type": "nim",
            "model_name": profile.model_name,
            "num_retries": profile.retries,
        }
    elif profile.endpoint_class == "openai_compatible":
        native = {
            "_type": "openai",
            "model_name": profile.model_name,
            "max_retries": profile.retries,
            "request_timeout": profile.timeout_sec,
        }
    else:
        raise NatWorkflowExecutionError(
            f"unsupported NAT model endpoint_class: {profile.endpoint_class}"
        )

    if profile.endpoint_url:
        native["base_url"] = _native_base_url(profile.endpoint_url)
    if profile.credential_env:
        native["api_key"] = f"${{{profile.credential_env}}}"
    if profile.temperature is not None:
        native["temperature"] = profile.temperature
    if profile.max_tokens is not None:
        native["max_tokens"] = profile.max_tokens
    return native


def _native_base_url(endpoint_url: str) -> str:
    for suffix in ("/chat/completions", "/completions"):
        if endpoint_url.endswith(suffix):
            return endpoint_url[: -len(suffix)]
    return endpoint_url


def _validate_runtime_available(nat_command: str) -> None:
    if importlib.util.find_spec("nat") is None:
        raise NatWorkflowExecutionError("NAT Python package is unavailable")
    if shutil.which(nat_command) is None:
        raise NatWorkflowExecutionError(f"NAT CLI command is unavailable: {nat_command}")


def _validate_workflow_inputs(
    config: NatWorkflowConfig,
    *,
    input_artifact_ids: list[str],
    output_artifact_ids: list[str],
) -> None:
    if not input_artifact_ids:
        raise NatWorkflowExecutionError("NAT execution requires input artifact IDs")
    if not output_artifact_ids:
        raise NatWorkflowExecutionError("NAT execution requires output artifact IDs")
    required_permissions = {
        permission
        for function_config in config.functions.values()
        for permission in function_config.permissions
    }
    validate_nat_permissions(config, sorted(required_permissions))


def _validate_required_traces(
    config: NatWorkflowConfig,
    traces: list[NatTraceRecord],
    *,
    output_artifact_ids: list[str],
) -> None:
    if not traces:
        raise NatWorkflowExecutionError(f"NAT workflow {config.name} produced no traces")
    bad_status = [
        trace.trace_id
        for trace in traces
        if trace.status != "succeeded" or trace.redaction_status != "passed"
    ]
    if bad_status:
        raise NatWorkflowExecutionError(
            f"NAT workflow contains non-succeeded or redaction-failed trace(s): {bad_status}"
        )

    unknown_functions = sorted(
        {trace.function_name for trace in traces if trace.function_name not in config.functions}
    )
    if unknown_functions:
        raise NatWorkflowExecutionError(
            f"NAT workflow trace(s) referenced undeclared function(s): {unknown_functions}"
        )
    undeclared_permissions = {
        trace.trace_id: sorted(
            set(trace.permissions) - set(config.functions[trace.function_name].permissions)
        )
        for trace in traces
        if sorted(set(trace.permissions) - set(config.functions[trace.function_name].permissions))
    }
    if undeclared_permissions:
        raise NatWorkflowExecutionError(
            "NAT workflow trace(s) referenced undeclared permission(s) for function(s): "
            f"{undeclared_permissions}"
        )

    by_step = {
        (trace.agent_role, trace.function_name): trace
        for trace in traces
        if trace.status == "succeeded" and trace.redaction_status == "passed"
    }
    missing_steps = [
        f"{step.agent_role}:{step.function}"
        for step in config.workflow.steps
        if (step.agent_role, step.function) not in by_step
    ]
    if missing_steps:
        raise NatWorkflowExecutionError(
            f"NAT workflow skipped required step trace(s): {missing_steps}"
        )
    missing_outputs = [trace.trace_id for trace in traces if not trace.output_artifact_ids]
    if missing_outputs:
        raise NatWorkflowExecutionError(
            f"NAT workflow trace(s) omitted output artifact IDs: {missing_outputs}"
        )
    required_trace_outputs = {
        artifact_id for artifact_id in output_artifact_ids if artifact_id != "nat_trace"
    }
    produced_trace_outputs = {
        artifact_id for trace in traces for artifact_id in trace.output_artifact_ids
    }
    missing_required_outputs = sorted(required_trace_outputs - produced_trace_outputs)
    if missing_required_outputs:
        raise NatWorkflowExecutionError(
            "NAT workflow trace(s) did not declare required output artifact ID(s): "
            f"{missing_required_outputs}"
        )


def _validate_output_artifacts(
    run_dir: Path,
    *,
    purpose: str,
    output_artifact_ids: list[str],
    hidden_seed_ids: list[int],
) -> None:
    for artifact_id in output_artifact_ids:
        if artifact_id == "nat_trace":
            continue
        if artifact_id.endswith("/latest"):
            continue
        if purpose == "implement_candidate" and _is_opencode_implementation_ref(artifact_id):
            continue
        path = run_dir / artifact_id
        if not path.exists():
            raise NatWorkflowExecutionError(f"NAT output artifact is missing: {path}")

    if purpose == "suggest":
        from .ideas import IdeaCatalog

        if not (run_dir / "ideas" / "index.jsonl").exists():
            raise NatWorkflowExecutionError("NAT suggest workflow omitted ideas/index.jsonl")
        try:
            selection = IdeaCatalog(run_dir).active_selection(max_items=10_000)
        except ValueError as exc:
            raise NatWorkflowExecutionError(str(exc)) from exc
        if not selection.ideas:
            raise NatWorkflowExecutionError(
                "NAT suggest workflow wrote no active IdeaRecord artifacts"
            )
        _scan_paths_for_seed_leaks(
            [*(run_dir / "ideas").glob("*.json"), run_dir / "ideas" / "index.jsonl"],
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "plan_candidates":
        from .selector import load_latest_selector_decision

        if load_latest_selector_decision(run_dir) is None:
            raise NatWorkflowExecutionError("NAT plan workflow wrote no SelectorDecision")
        task_packet_path = _latest_task_packet_path(run_dir)
        if task_packet_path is None:
            raise NatWorkflowExecutionError("NAT plan workflow wrote no CodingTaskPacket")
        task_packet = read_json_artifact(task_packet_path, CodingTaskPacket)
        prompt_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
        prompt_meta_path = run_dir / "prompts" / f"{task_packet.prompt_id}.json"
        if not prompt_path.exists() or not prompt_meta_path.exists():
            raise NatWorkflowExecutionError(
                "NAT plan workflow omitted prompt markdown or metadata artifact"
            )
        _validate_task_packet_prompt_metadata(task_packet, prompt_meta_path)
        _scan_paths_for_seed_leaks(
            [
                *sorted((run_dir / "selector").glob("selector_*.json")),
                task_packet_path,
                prompt_path,
                prompt_meta_path,
            ],
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "implement_candidate":
        _validate_opencode_implementation_outputs(
            run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "analyze":
        from .models import AnalysisReport
        from .solution_db import load_solution_database

        report_paths = sorted((run_dir / "analysis").glob("*/analysis_report.json"))
        if not report_paths:
            raise NatWorkflowExecutionError("NAT analysis workflow wrote no AnalysisReport")
        markdown_paths: list[Path] = []
        for report_path in report_paths:
            read_json_artifact(report_path, AnalysisReport)
            markdown_path = report_path.parent / "report.md"
            if not markdown_path.exists():
                raise NatWorkflowExecutionError(
                    f"NAT analysis workflow omitted markdown report: {markdown_path}"
                )
            markdown_paths.append(markdown_path)
        if not (run_dir / "analysis_summary.json").exists():
            raise NatWorkflowExecutionError("NAT analysis workflow omitted analysis_summary.json")
        if not (run_dir / "solution_database.jsonl").exists():
            raise NatWorkflowExecutionError("NAT analysis workflow omitted solution_database.jsonl")
        if not (run_dir / "solution_database_index.json").exists():
            raise NatWorkflowExecutionError(
                "NAT analysis workflow omitted solution_database_index.json"
            )
        if not load_solution_database(run_dir):
            raise NatWorkflowExecutionError("NAT analysis workflow wrote no solution records")
        _scan_paths_for_seed_leaks(
            [
                *report_paths,
                *markdown_paths,
                run_dir / "analysis_summary.json",
                run_dir / "solution_database.jsonl",
                run_dir / "solution_database_index.json",
            ],
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "promote":
        from .nat_tools import NatPromotionDraftProse

        checked_paths = [
            _artifact_path(run_dir, artifact_id)
            for artifact_id in output_artifact_ids
            if artifact_id != "nat_trace" and not artifact_id.endswith("/latest")
        ]
        draft_paths = [path for path in checked_paths if path.name == "promotion_draft.json"]
        if not draft_paths:
            raise NatWorkflowExecutionError(
                "NAT promotion workflow must declare a prose-only promotion_draft.json output"
            )
        for draft_path in draft_paths:
            read_json_artifact(draft_path, NatPromotionDraftProse)
        _scan_paths_for_seed_leaks(
            draft_paths,
            hidden_seed_ids=hidden_seed_ids,
        )


def _latest_task_packet_path(run_dir: Path) -> Path | None:
    task_paths = sorted((run_dir / "task_packets").glob("task_*.json"))
    if not task_paths:
        return None
    return max(task_paths, key=lambda path: (path.stat().st_mtime_ns, path.name))


def _validate_task_packet_prompt_metadata(
    task_packet: CodingTaskPacket,
    prompt_meta_path: Path,
) -> None:
    try:
        metadata = json.loads(prompt_meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NatWorkflowExecutionError(
            f"NAT plan workflow wrote invalid prompt metadata: {prompt_meta_path}"
        ) from exc
    if not isinstance(metadata, dict):
        raise NatWorkflowExecutionError(
            f"NAT plan workflow prompt metadata is not an object: {prompt_meta_path}"
        )
    if metadata.get("prompt_id") != task_packet.prompt_id:
        raise NatWorkflowExecutionError(
            "NAT plan workflow task packet prompt_id does not match prompt metadata"
        )
    if metadata.get("prompt_hash") != task_packet.prompt_hash:
        raise NatWorkflowExecutionError(
            "NAT plan workflow task packet prompt_hash does not match prompt metadata"
        )


def _artifact_path(run_dir: Path, artifact_id: str) -> Path:
    path = Path(artifact_id)
    return path if path.is_absolute() else run_dir / path


def _validate_opencode_implementation_outputs(
    run_dir: Path,
    *,
    output_artifact_ids: list[str],
    hidden_seed_ids: list[int],
) -> None:
    manifest_paths = _opencode_job_manifest_paths(run_dir, output_artifact_ids)
    if not manifest_paths:
        raise NatWorkflowExecutionError("NAT implement workflow wrote no OpenCode job manifest")

    checked_paths: list[Path] = []
    manifests: list[OpenCodeJobManifest] = []
    for manifest_path in manifest_paths:
        manifest = read_json_artifact(manifest_path, OpenCodeJobManifest)
        manifests.append(manifest)
        checked_paths.append(manifest_path)

    run_record_paths = _opencode_run_record_paths(run_dir, output_artifact_ids)
    if _expects_opencode_run_record(output_artifact_ids) and not run_record_paths:
        raise NatWorkflowExecutionError("NAT implement workflow wrote no OpenCode run record")

    for run_record_path in run_record_paths:
        run_record = read_json_artifact(run_record_path, OpenCodeRunRecord)
        checked_paths.append(run_record_path)
        if not any(manifest.manifest_id == run_record.manifest_id for manifest in manifests):
            raise NatWorkflowExecutionError(
                "OpenCode run record does not match any declared job manifest"
            )
        summary_paths = _opencode_output_summary_paths(
            run_dir,
            output_artifact_ids,
            run_record,
        )
        if run_record.status == "succeeded" and not summary_paths:
            raise NatWorkflowExecutionError(
                "succeeded OpenCode run is missing candidate workspace output summary"
            )
        for summary_path in summary_paths:
            read_json_artifact(summary_path, CandidateWorkspaceOutputSummary)
            checked_paths.append(summary_path)
        if run_record.status == "succeeded":
            _validate_candidate_outputs_exist(run_dir, output_artifact_ids, run_record)

    _scan_paths_for_seed_leaks(checked_paths, hidden_seed_ids=hidden_seed_ids)


def _opencode_job_manifest_paths(run_dir: Path, artifact_ids: list[str]) -> list[Path]:
    explicit = [
        _artifact_path(run_dir, artifact_id)
        for artifact_id in artifact_ids
        if _is_opencode_job_manifest_ref(artifact_id)
    ]
    paths = [path for path in explicit if path.exists() and path.is_file()]
    if any(artifact_id.endswith("/latest") for artifact_id in artifact_ids):
        paths.extend(sorted((run_dir / "opencode" / "jobs").glob("*.json")))
    if not paths:
        paths.extend(sorted((run_dir / "opencode" / "jobs").glob("*.json")))
    return sorted(set(paths))


def _is_opencode_job_manifest_ref(artifact_id: str) -> bool:
    path = Path(artifact_id)
    return (
        artifact_id == "opencode_job_manifest"
        or path.parts[:2] == ("opencode", "jobs")
        or artifact_id.endswith("/opencode_job_manifest")
    )


def _is_opencode_implementation_ref(artifact_id: str) -> bool:
    return (
        _is_opencode_job_manifest_ref(artifact_id)
        or _is_opencode_run_record_ref(artifact_id)
        or _is_opencode_output_summary_ref(artifact_id)
        or _is_candidate_artifact_dir_ref(artifact_id)
    )


def _opencode_run_record_paths(run_dir: Path, artifact_ids: list[str]) -> list[Path]:
    explicit = [
        _artifact_path(run_dir, artifact_id)
        for artifact_id in artifact_ids
        if _is_opencode_run_record_ref(artifact_id)
    ]
    paths = [path for path in explicit if path.exists() and path.is_file()]
    if any(
        artifact_id in {"opencode_run_record", "opencode/runs/latest"}
        for artifact_id in artifact_ids
    ):
        paths.extend(sorted((run_dir / "opencode" / "runs").glob("*_run.json")))
    return sorted(set(paths))


def _is_opencode_run_record_ref(artifact_id: str) -> bool:
    path = Path(artifact_id)
    return (
        artifact_id == "opencode_run_record"
        or path.name.endswith("_run.json")
        or artifact_id == "opencode/runs/latest"
    )


def _expects_opencode_run_record(artifact_ids: list[str]) -> bool:
    return any(_is_opencode_run_record_ref(artifact_id) for artifact_id in artifact_ids)


def _opencode_output_summary_paths(
    run_dir: Path,
    artifact_ids: list[str],
    run_record: OpenCodeRunRecord,
) -> list[Path]:
    explicit = [
        _artifact_path(run_dir, artifact_id)
        for artifact_id in artifact_ids
        if _is_opencode_output_summary_ref(artifact_id)
    ]
    paths = [path for path in explicit if path.exists() and path.is_file()]
    default_path = run_dir / "opencode" / "runs" / f"{run_record.manifest_id}_outputs.json"
    if default_path.exists():
        paths.append(default_path)
    return sorted(set(paths))


def _is_opencode_output_summary_ref(artifact_id: str) -> bool:
    path = Path(artifact_id)
    return artifact_id == "candidate_workspace_output_summary" or path.name.endswith(
        "_outputs.json"
    )


def _validate_candidate_outputs_exist(
    run_dir: Path,
    artifact_ids: list[str],
    run_record: OpenCodeRunRecord,
) -> None:
    candidate_dirs = [
        _artifact_path(run_dir, artifact_id)
        for artifact_id in artifact_ids
        if _is_candidate_artifact_dir_ref(artifact_id)
    ]
    if not candidate_dirs:
        candidate_dirs = [run_dir / "candidates" / run_record.task_packet_id]
    missing = [
        relative
        for relative in run_record.accepted_output_paths
        if not any((candidate_dir / relative).exists() for candidate_dir in candidate_dirs)
    ]
    if missing:
        raise NatWorkflowExecutionError(
            f"succeeded OpenCode run is missing accepted candidate output(s): {missing}"
        )


def _is_candidate_artifact_dir_ref(artifact_id: str) -> bool:
    return artifact_id == "candidate_artifact" or Path(artifact_id).parts[:1] == ("candidates",)


def _scan_paths_for_seed_leaks(paths: list[Path], *, hidden_seed_ids: list[int]) -> None:
    if not hidden_seed_ids:
        return
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            payload: Any = json.loads(text)
        except json.JSONDecodeError:
            payload = text
        leaked = find_seed_id_leaks(payload, hidden_seed_ids)
        if leaked:
            raise NatWorkflowExecutionError(
                f"NAT artifact failed hidden seed redaction check: {path}"
            )


def _redact_hidden_seed_diagnostics(text: str, hidden_seed_ids: list[int]) -> str:
    redacted = redact_seed_id_tokens(text, hidden_seed_ids)
    for seed_id in hidden_seed_ids:
        redacted = redacted.replace(str(seed_id), "[REDACTED_HIDDEN_PROMOTION_SEED]")
    redacted = redacted.replace("hidden_promotion", "[REDACTED_HIDDEN_PATH]")
    redacted = redacted.replace("hidden_stress", "[REDACTED_HIDDEN_PATH]")
    return redacted


__all__ = [
    "NatWorkflowExecutionError",
    "NatWorkflowExecutionResult",
    "NatWorkflowExecutor",
    "NatWorkflowExecutorProtocol",
    "collect_validated_nat_result",
    "materialize_native_nat_config",
    "nat_package_available",
]
