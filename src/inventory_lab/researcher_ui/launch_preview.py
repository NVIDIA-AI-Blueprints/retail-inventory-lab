"""Preview-only config validation, command rendering, and launch audits.

These helpers are downstream of validated configs and persisted artifacts. They
never construct simulators, start subprocesses, allocate rollout batches, or
write audit artifacts unless the explicit ``write_launch_audit_record`` helper
is called by an approved launch flow.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from inventory_lab.config.discovery import DiscoveryConfig
from inventory_lab.config.experiment import load_experiment

CommandKind = Literal[
    "evaluate",
    "dashboard",
    "discover-evaluate",
    "discover-run",
    "discover-promote",
]
DryRunStatus = Literal["not_run", "passed", "failed"]
ExecutionStatus = Literal["not_started", "running", "passed", "failed", "cancelled"]
PermissionState = Literal["preview_only", "approved", "denied"]
PreviewSeverity = Literal["info", "warning", "error"]

_DASHBOARD_REQUIRED_ARTIFACTS = (
    "summary.json",
    "episodes.parquet",
    "node_sku_kpis.parquet",
)


@dataclass(frozen=True)
class LaunchPreviewIssue:
    """Actionable dry-run diagnostic for a previewed launch."""

    severity: PreviewSeverity
    message: str
    path: str | None = None
    field: str | None = None


@dataclass(frozen=True)
class ConfigValidationPreview:
    """Schema-backed config validation result for display and audits."""

    config_kind: Literal["discovery", "experiment"]
    config_path: str
    dry_run_status: DryRunStatus
    snapshot_sha256: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    issues: tuple[LaunchPreviewIssue, ...] = ()


@dataclass(frozen=True)
class LaunchPreview:
    """Preview-only command and audit metadata for a launch-capable workflow."""

    command_kind: CommandKind
    label: str
    command_preview: tuple[str, ...]
    permission_state: PermissionState = "preview_only"
    dry_run_status: DryRunStatus = "not_run"
    execution_status: ExecutionStatus = "not_started"
    input_artifact_ids: tuple[str, ...] = ()
    config_snapshot_path: str | None = None
    config_snapshot_sha256: str | None = None
    output_root: str | None = None
    expected_outputs: tuple[str, ...] = ()
    validation: ConfigValidationPreview | None = None
    issues: tuple[LaunchPreviewIssue, ...] = ()


def validate_discovery_config(config_path: str | Path) -> ConfigValidationPreview:
    """Validate a discovery YAML without exposing hidden promotion seed details."""
    path = Path(config_path)
    issues: list[LaunchPreviewIssue] = []
    raw = _load_yaml_mapping(path, issues)
    if raw is None:
        return ConfigValidationPreview(
            config_kind="discovery",
            config_path=str(path),
            dry_run_status="failed",
            snapshot_sha256=_file_sha256(path),
            issues=tuple(issues),
        )

    try:
        config = DiscoveryConfig(**raw)
    except ValidationError as exc:
        issues.extend(_validation_issues(exc, path))
        return ConfigValidationPreview(
            config_kind="discovery",
            config_path=str(path),
            dry_run_status="failed",
            snapshot_sha256=_file_sha256(path),
            issues=tuple(issues),
        )
    except ValueError as exc:
        issues.append(LaunchPreviewIssue("error", str(exc), path=str(path)))
        return ConfigValidationPreview(
            config_kind="discovery",
            config_path=str(path),
            dry_run_status="failed",
            snapshot_sha256=_file_sha256(path),
            issues=tuple(issues),
        )

    return ConfigValidationPreview(
        config_kind="discovery",
        config_path=str(path),
        dry_run_status="passed",
        snapshot_sha256=_file_sha256(path),
        summary=_discovery_summary(config),
    )


def validate_experiment_config(config_path: str | Path) -> ConfigValidationPreview:
    """Validate an experiment YAML without constructing a simulator."""
    path = Path(config_path)
    issues: list[LaunchPreviewIssue] = []
    if not path.exists():
        issues.append(LaunchPreviewIssue("error", "Experiment config does not exist.", str(path)))
        return ConfigValidationPreview(
            config_kind="experiment",
            config_path=str(path),
            dry_run_status="failed",
            issues=tuple(issues),
        )
    try:
        config = load_experiment(path)
    except ValidationError as exc:
        issues.extend(_validation_issues(exc, path))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        issues.append(LaunchPreviewIssue("error", str(exc), str(path)))

    if issues:
        return ConfigValidationPreview(
            config_kind="experiment",
            config_path=str(path),
            dry_run_status="failed",
            snapshot_sha256=_file_sha256(path),
            issues=tuple(issues),
        )

    summary = {
        "name": config.metadata.name,
        "execution_mode": config.execution.mode,
        "network": str(config.network),
        "demand": str(config.demand),
        "lead_times": str(config.lead_times),
        "costs": str(config.costs),
        "policy": str(config.policy),
        "simulator": str(config.simulator),
    }
    return ConfigValidationPreview(
        config_kind="experiment",
        config_path=str(path),
        dry_run_status="passed",
        snapshot_sha256=_file_sha256(path),
        summary=summary,
    )


def build_discover_evaluate_preview(
    discovery_config_path: str | Path,
    *,
    candidate: str,
    output: str | Path,
    gate: str | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-evaluate`` without importing a candidate."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-evaluate",
        str(discovery_config_path),
        "--candidate",
        candidate,
        "--output",
        str(output),
    ]
    if gate:
        command.extend(["--gate", gate])

    issues = list(validation.issues)
    _validate_candidate_reference(candidate, issues)
    _validate_discovery_output_path(validation, output, issues)
    return _launch_preview(
        command_kind="discover-evaluate",
        label="Evaluate Candidate",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(str(discovery_config_path), candidate),
        output_root=str(output),
        expected_outputs=("score.json", "candidate_record.json", "resolved_config.json"),
    )


def build_discover_run_preview(
    discovery_config_path: str | Path,
    *,
    output: str | Path,
    max_candidates: int = 100,
    automation_level: str | None = None,
    wall_clock_budget_sec: float | None = None,
    gpu_hour_budget: float | None = None,
    batch_size: int | None = None,
    planning_interval: int | None = None,
    max_failure_rate: float | None = None,
    max_repeated_failures: int | None = None,
    max_no_improvement_batches: int | None = None,
    max_workers: int = 1,
    gate: str | None = None,
    resume: bool = True,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-run`` without scheduling candidates."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-run",
        str(discovery_config_path),
        "--output",
        str(output),
        "--max-candidates",
        str(max_candidates),
        "--max-workers",
        str(max_workers),
        "--resume" if resume else "--no-resume",
    ]
    optional_args = {
        "--automation-level": automation_level,
        "--wall-clock-budget-sec": wall_clock_budget_sec,
        "--gpu-hour-budget": gpu_hour_budget,
        "--batch-size": batch_size,
        "--planning-interval": planning_interval,
        "--max-failure-rate": max_failure_rate,
        "--max-repeated-failures": max_repeated_failures,
        "--max-no-improvement-batches": max_no_improvement_batches,
    }
    for flag, value in optional_args.items():
        if value is not None:
            command.extend([flag, str(value)])
    if gate:
        command.extend(["--gate", gate])

    issues = list(validation.issues)
    if max_candidates <= 0:
        issues.append(LaunchPreviewIssue("error", "max_candidates must be positive."))
    if max_workers <= 0:
        issues.append(LaunchPreviewIssue("error", "max_workers must be positive."))
    if automation_level is not None and automation_level not in {"manual", "assisted", "adaptive"}:
        issues.append(
            LaunchPreviewIssue(
                "error",
                "automation_level must be manual, assisted, or adaptive.",
            )
        )
    if wall_clock_budget_sec is not None and wall_clock_budget_sec <= 0:
        issues.append(LaunchPreviewIssue("error", "wall_clock_budget_sec must be positive."))
    if gpu_hour_budget is not None and gpu_hour_budget <= 0:
        issues.append(LaunchPreviewIssue("error", "gpu_hour_budget must be positive."))
    if batch_size is not None and batch_size <= 0:
        issues.append(LaunchPreviewIssue("error", "batch_size must be positive."))
    if planning_interval is not None and planning_interval <= 0:
        issues.append(LaunchPreviewIssue("error", "planning_interval must be positive."))
    if max_failure_rate is not None and not 0.0 <= max_failure_rate <= 1.0:
        issues.append(
            LaunchPreviewIssue(
                "error",
                "max_failure_rate must be between 0 and 1 inclusive.",
            )
        )
    if max_repeated_failures is not None and max_repeated_failures <= 0:
        issues.append(LaunchPreviewIssue("error", "max_repeated_failures must be positive."))
    if max_no_improvement_batches is not None and max_no_improvement_batches <= 0:
        issues.append(
            LaunchPreviewIssue("error", "max_no_improvement_batches must be positive.")
        )
    _validate_discovery_output_path(validation, output, issues)
    return _launch_preview(
        command_kind="discover-run",
        label="Run Discovery",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=(str(discovery_config_path),),
        output_root=str(output),
        expected_outputs=(
            "candidate_store.json",
            "journal.jsonl",
            "experiment_tree.json",
            "run_summary.json",
            "throughput_summary.json",
        ),
    )


def build_discover_promote_preview(
    run_dir: str | Path,
    *,
    candidate_node_id: str,
    output: str | Path | None = None,
    validation_commands: Sequence[str] | None = None,
    risks: Sequence[str] | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-promote`` without writing review artifacts."""
    run_path = Path(run_dir)
    output_root = Path(output) if output is not None else run_path / candidate_node_id
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-promote",
        str(run_path),
        candidate_node_id,
    ]
    if output is not None:
        command.extend(["--output", str(output)])
    for validation_command in validation_commands or ():
        command.extend(["--validation-command", validation_command])
    for risk in risks or ():
        command.extend(["--risk", risk])

    issues: list[LaunchPreviewIssue] = []
    if not run_path.is_dir():
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Discovery run directory does not exist.",
                str(run_path),
            )
        )
    if not candidate_node_id.strip():
        issues.append(LaunchPreviewIssue("error", "candidate_node_id must not be empty."))
    elif run_path.is_dir() and not _candidate_node_exists(run_path, candidate_node_id):
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"Candidate node {candidate_node_id!r} was not found in candidate_store.json.",
                str(run_path / "candidate_store.json"),
            )
        )

    return _launch_preview(
        command_kind="discover-promote",
        label="Prepare Promotion Review",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=(str(run_path), candidate_node_id),
        output_root=str(output_root),
        expected_outputs=("champion_review.json", "champion_pr.md"),
    )


def build_evaluate_preview(
    experiment_config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
    model_uri: str | None = None,
    trajectories: bool = False,
) -> LaunchPreview:
    """Preview ``inventory-lab evaluate`` without constructing the evaluator."""
    validation = validate_experiment_config(experiment_config_path)
    command = ["uv", "run", "inventory-lab", "evaluate", str(experiment_config_path)]
    if checkpoint is not None:
        command.extend(["--checkpoint", str(checkpoint)])
    if model_uri is not None:
        command.extend(["--model-uri", model_uri])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    if trajectories:
        command.append("--trajectories")

    issues = list(validation.issues)
    if checkpoint is not None and not Path(checkpoint).exists():
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Checkpoint path does not exist.",
                str(checkpoint),
            )
        )
    return _launch_preview(
        command_kind="evaluate",
        label="Evaluate Policy",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(experiment_config_path), str(checkpoint) if checkpoint else None
        ),
        output_root=str(output_dir) if output_dir is not None else None,
        expected_outputs=(
            "summary.json",
            "episodes.parquet",
            "node_sku_kpis.parquet",
            "manifest.json",
        ),
    )


def build_dashboard_preview(
    results_dir: str | Path,
    *,
    context_dir: str | Path | None = None,
    port: int = 8050,
) -> LaunchPreview:
    """Preview ``inventory-lab dashboard`` and verify dashboard-ready artifacts."""
    path = Path(results_dir)
    command = ["uv", "run", "inventory-lab", "dashboard", str(path)]
    if context_dir is not None:
        command.extend(["--context-dir", str(context_dir)])
    if port != 8050:
        command.extend(["--port", str(port)])

    issues: list[LaunchPreviewIssue] = []
    if not path.is_dir():
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Dashboard results directory does not exist.",
                str(path),
            )
        )
    else:
        missing = [name for name in _DASHBOARD_REQUIRED_ARTIFACTS if not (path / name).exists()]
        if missing:
            issues.append(
                LaunchPreviewIssue(
                    "error",
                    f"Missing dashboard artifacts: {', '.join(missing)}.",
                    str(path),
                )
            )
    if context_dir is not None and not Path(context_dir).is_dir():
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Dashboard context directory does not exist.",
                str(context_dir),
            )
        )
    if port <= 0:
        issues.append(LaunchPreviewIssue("error", "Dashboard port must be positive."))

    return _launch_preview(
        command_kind="dashboard",
        label="Open KPI Dashboard",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=_input_ids(str(path), str(context_dir) if context_dir else None),
        output_root=None,
        expected_outputs=(),
    )


def build_launch_audit_record(
    preview: LaunchPreview,
    *,
    actor: str = "local_user_or_service_identity",
    audit_id: str | None = None,
    requested_at: str | None = None,
    code_revision: str | None = None,
    environment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a serializable ``ui_launch_request`` audit record."""
    created_at = requested_at or datetime.now(UTC).isoformat()
    stable_audit_id = audit_id or f"ui_launch_{created_at.replace(':', '').replace('+', 'Z')}"
    return {
        "schema_version": 1,
        "audit_id": stable_audit_id,
        "surface": "config_composer",
        "actor": actor,
        "requested_at": created_at,
        "permission_state": preview.permission_state,
        "command_kind": preview.command_kind,
        "command_preview": list(preview.command_preview),
        "input_artifact_ids": list(preview.input_artifact_ids),
        "config_snapshot_path": preview.config_snapshot_path,
        "config_snapshot_sha256": preview.config_snapshot_sha256,
        "output_root": preview.output_root,
        "expected_outputs": list(preview.expected_outputs),
        "dry_run_status": preview.dry_run_status,
        "execution_status": preview.execution_status,
        "code_revision": code_revision or _git_revision(),
        "environment": dict(environment or {}),
        "started_at": None,
        "completed_at": None,
    }


def write_launch_audit_record(
    preview: LaunchPreview,
    *,
    audit_root: str | Path,
    actor: str = "local_user_or_service_identity",
    audit_id: str | None = None,
    code_revision: str | None = None,
    environment: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a preview or approved launch request as an explicit artifact."""
    record = build_launch_audit_record(
        preview,
        actor=actor,
        audit_id=audit_id,
        code_revision=code_revision,
        environment=environment,
    )
    root = Path(audit_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{record['audit_id']}.json"
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def _launch_preview(
    *,
    command_kind: CommandKind,
    label: str,
    command: Sequence[str],
    validation: ConfigValidationPreview | None,
    issues: Sequence[LaunchPreviewIssue],
    input_artifact_ids: Sequence[str],
    output_root: str | None,
    expected_outputs: Sequence[str],
) -> LaunchPreview:
    dry_run_status: DryRunStatus = "failed" if issues else "passed"
    snapshot_path = validation.config_path if validation is not None else None
    snapshot_sha = validation.snapshot_sha256 if validation is not None else None
    return LaunchPreview(
        command_kind=command_kind,
        label=label,
        command_preview=tuple(command),
        dry_run_status=dry_run_status,
        input_artifact_ids=tuple(input_artifact_ids),
        config_snapshot_path=snapshot_path,
        config_snapshot_sha256=snapshot_sha,
        output_root=output_root,
        expected_outputs=tuple(expected_outputs),
        validation=validation,
        issues=tuple(issues),
    )


def _load_yaml_mapping(path: Path, issues: list[LaunchPreviewIssue]) -> dict[str, Any] | None:
    if not path.exists():
        issues.append(LaunchPreviewIssue("error", "Config file does not exist.", str(path)))
        return None
    try:
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except OSError as exc:
        issues.append(LaunchPreviewIssue("error", f"Could not read config: {exc}", str(path)))
        return None
    except yaml.YAMLError as exc:
        issues.append(LaunchPreviewIssue("error", f"Invalid YAML: {exc}", str(path)))
        return None
    if not isinstance(raw, dict):
        issues.append(LaunchPreviewIssue("error", "Config must be a YAML mapping.", str(path)))
        return None
    return raw


def _validation_issues(exc: ValidationError, path: Path) -> list[LaunchPreviewIssue]:
    issues: list[LaunchPreviewIssue] = []
    for error in exc.errors():
        loc = ".".join(str(part) for part in error.get("loc", ()))
        issues.append(
            LaunchPreviewIssue(
                "error",
                str(error.get("msg", "validation error")),
                str(path),
                loc or None,
            )
        )
    return issues


def _discovery_summary(config: DiscoveryConfig) -> dict[str, Any]:
    return {
        "name": config.name,
        "schema_version": config.schema_version,
        "artifact_root": str(config.artifact_root),
        "target": {
            "scenario": config.target.scenario,
            "experiment": str(config.target.experiment),
            "primary_metric": config.target.primary_metric,
        },
        "candidate": {
            "family": config.candidate.family,
            "representations": list(config.candidate.representations),
            "action_shape": config.candidate.action_shape,
            "allowed_imports": list(config.candidate.allowed_imports),
            "mutation_scope": list(config.candidate.mutation_scope),
        },
        "seed_bundles": {
            "search": {
                "path": str(config.seeds.search),
                "candidate_visible": True,
            },
            "validation": {
                "path": str(config.seeds.validation),
                "candidate_visible": True,
            },
            "promotion": {
                "path": "<hidden>",
                "candidate_visible": False,
                "seed_ids": "<hidden>",
                "hidden_stress_paths": "<hidden>",
            },
            "common_random_numbers": config.seeds.common_random_numbers,
        },
        "gates": [
            {
                "name": gate.name,
                "kind": gate.kind or gate.name,
                "seed_split": gate.seed_split,
                "timeout_sec": gate.budget.timeout_sec,
                "memory_bytes": gate.budget.memory_bytes,
                "device": gate.budget.device,
                "num_envs": gate.budget.num_envs,
                "episode_horizon": gate.budget.episode_horizon,
            }
            for gate in config.gates
        ],
    }


def _validate_candidate_reference(candidate: str, issues: list[LaunchPreviewIssue]) -> None:
    if not candidate.strip():
        issues.append(LaunchPreviewIssue("error", "Candidate reference must not be empty."))
        return
    if candidate.startswith("builtin:"):
        return
    candidate_path = Path(candidate)
    if not candidate_path.exists():
        issues.append(LaunchPreviewIssue("error", "Candidate path does not exist.", candidate))


def _validate_discovery_output_path(
    validation: ConfigValidationPreview,
    output: str | Path,
    issues: list[LaunchPreviewIssue],
) -> None:
    if validation.dry_run_status != "passed":
        return
    artifact_root = validation.summary.get("artifact_root")
    if not isinstance(artifact_root, str) or not artifact_root:
        return
    if not _is_relative_to(Path(output), Path(artifact_root)):
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Output path must stay under the discovery config artifact_root.",
                str(output),
                "output",
            )
        )


def _is_relative_to(path: Path, root: Path) -> bool:
    path_resolved = path.resolve(strict=False)
    root_resolved = root.resolve(strict=False)
    return path_resolved == root_resolved or root_resolved in path_resolved.parents


def _candidate_node_exists(run_dir: Path, candidate_node_id: str) -> bool:
    store_path = run_dir / "candidate_store.json"
    if not store_path.exists():
        return False
    try:
        payload = json.loads(store_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    nodes: Any = payload.get("nodes") if isinstance(payload, Mapping) else payload
    if not isinstance(nodes, list):
        return False
    return any(
        isinstance(node, Mapping) and node.get("node_id") == candidate_node_id for node in nodes
    )


def _file_sha256(path: Path) -> str | None:
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _input_ids(*values: str | None) -> tuple[str, ...]:
    return tuple(value for value in values if value)


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


__all__ = [
    "CommandKind",
    "ConfigValidationPreview",
    "DryRunStatus",
    "ExecutionStatus",
    "LaunchPreview",
    "LaunchPreviewIssue",
    "PermissionState",
    "build_dashboard_preview",
    "build_discover_evaluate_preview",
    "build_discover_promote_preview",
    "build_discover_run_preview",
    "build_evaluate_preview",
    "build_launch_audit_record",
    "validate_discovery_config",
    "validate_experiment_config",
    "write_launch_audit_record",
]
