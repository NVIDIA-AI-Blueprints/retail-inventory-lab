"""Fail-closed runner boundary for mandatory NAT discovery workflows."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .artifacts import DiscoveryArtifactStore, read_json_artifact
from .models import CodingTaskPacket, NatTraceRecord
from .nat_tools import (
    NAT_HIDDEN_SEED_IDS_ENV,
    NatWorkflowConfig,
    load_nat_workflow_config,
    nat_trace_log_path,
    validate_nat_permissions,
)
from .seed_visibility import find_seed_id_leaks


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
    ) -> None:
        self.nat_command = nat_command or "nat"
        self.cwd = cwd
        self.env = env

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
        nat_env = {
            "INVENTORY_LAB_DISCOVERY_RUN_DIR": str(run_dir),
            "INVENTORY_LAB_NAT_INPUT": json.dumps(payload, sort_keys=True),
            "INVENTORY_LAB_NAT_OUTPUT_ARTIFACT_IDS": json.dumps(output_artifact_ids),
        }
        if hidden_seed_ids is not None:
            nat_env[NAT_HIDDEN_SEED_IDS_ENV] = json.dumps(hidden_seed_ids)
        env.update(nat_env)
        command = [
            self.nat_command,
            "run",
            "--config_file",
            str(workflow_config_path),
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
            details = stderr or stdout or f"exit code {completed.returncode}"
            raise NatWorkflowExecutionError(
                f"NAT workflow failed for {workflow_config_path}: {details}"
            )
        return collect_validated_nat_result(
            config,
            workflow_config_path=workflow_config_path,
            run_dir=run_dir,
            output_artifact_ids=output_artifact_ids,
            hidden_seed_ids=hidden_seed_ids or [],
        )


def collect_validated_nat_result(
    config: NatWorkflowConfig,
    *,
    workflow_config_path: Path,
    run_dir: Path,
    output_artifact_ids: list[str],
    hidden_seed_ids: list[int],
) -> NatWorkflowExecutionResult:
    """Read and validate NAT-produced traces and output artifacts."""
    store = DiscoveryArtifactStore(run_dir)
    trace_path = store.path_for(nat_trace_log_path(config))
    if not trace_path.exists():
        raise NatWorkflowExecutionError(
            f"NAT workflow {config.name} did not write required trace log: {trace_path}"
        )
    traces = store.read_jsonl(nat_trace_log_path(config), NatTraceRecord)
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


def nat_package_available() -> bool:
    """Return whether the NAT Python package and CLI entrypoint are visible."""
    return importlib.util.find_spec("nat") is not None and shutil.which("nat") is not None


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
        path = run_dir / artifact_id
        if not path.exists():
            raise NatWorkflowExecutionError(f"NAT output artifact is missing: {path}")

    if purpose == "suggest":
        from .ideas import load_idea_records

        ideas = load_idea_records(run_dir)
        if not ideas:
            raise NatWorkflowExecutionError("NAT suggest workflow wrote no IdeaRecord artifacts")
        if not (run_dir / "ideas" / "index.jsonl").exists():
            raise NatWorkflowExecutionError("NAT suggest workflow omitted ideas/index.jsonl")
        _scan_paths_for_seed_leaks(
            [*(run_dir / "ideas").glob("*.json"), run_dir / "ideas" / "index.jsonl"],
            hidden_seed_ids=hidden_seed_ids,
        )
    elif purpose == "plan_candidates":
        from .selector import load_latest_selector_decision

        if load_latest_selector_decision(run_dir) is None:
            raise NatWorkflowExecutionError("NAT plan workflow wrote no SelectorDecision")
        task_paths = sorted((run_dir / "task_packets").glob("task_*.json"))
        if not task_paths:
            raise NatWorkflowExecutionError("NAT plan workflow wrote no CodingTaskPacket")
        task_packet = read_json_artifact(task_paths[-1], CodingTaskPacket)
        prompt_path = run_dir / "prompts" / f"{task_packet.prompt_id}.md"
        prompt_meta_path = run_dir / "prompts" / f"{task_packet.prompt_id}.json"
        if not prompt_path.exists() or not prompt_meta_path.exists():
            raise NatWorkflowExecutionError(
                "NAT plan workflow omitted prompt markdown or metadata artifact"
            )
        _scan_paths_for_seed_leaks(
            [
                *sorted((run_dir / "selector").glob("selector_*.json")),
                *task_paths,
                prompt_path,
                prompt_meta_path,
            ],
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
        from .promotion import ChampionPromotionArtifact

        checked_paths = [
            _artifact_path(run_dir, artifact_id)
            for artifact_id in output_artifact_ids
            if artifact_id != "nat_trace" and not artifact_id.endswith("/latest")
        ]
        review_paths = [path for path in checked_paths if path.name == "champion_review.json"]
        pr_paths = [path for path in checked_paths if path.name == "champion_pr.md"]
        if not review_paths or not pr_paths:
            raise NatWorkflowExecutionError(
                "NAT promotion workflow must declare champion_review.json and "
                "champion_pr.md outputs"
            )
        for review_path in review_paths:
            read_json_artifact(review_path, ChampionPromotionArtifact)
        for pr_path in pr_paths:
            if not pr_path.exists():
                raise NatWorkflowExecutionError(f"NAT promotion PR draft is missing: {pr_path}")
        _scan_paths_for_seed_leaks(
            [*review_paths, *pr_paths],
            hidden_seed_ids=hidden_seed_ids,
        )


def _artifact_path(run_dir: Path, artifact_id: str) -> Path:
    path = Path(artifact_id)
    return path if path.is_absolute() else run_dir / path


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


__all__ = [
    "NatWorkflowExecutionError",
    "NatWorkflowExecutionResult",
    "NatWorkflowExecutor",
    "NatWorkflowExecutorProtocol",
    "collect_validated_nat_result",
    "nat_package_available",
]
