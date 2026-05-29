"""Preview-only config validation, command rendering, and launch audits.

These helpers are downstream of validated configs and persisted artifacts. They
never construct simulators, start subprocesses, allocate rollout batches, or
write audit artifacts unless the explicit ``write_launch_audit_record`` helper
is called by an approved launch flow.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from inventory_lab.config.compute import find_repo_root
from inventory_lab.config.discovery import DiscoveryConfig
from inventory_lab.config.experiment import load_experiment
from inventory_lab.discovery.seed_visibility import find_seed_id_leaks

CommandKind = Literal[
    "evaluate",
    "dashboard",
    "discover-baseline",
    "discover-evaluate",
    "discover-review",
    "discover-suggest",
    "discover-plan-candidates",
    "discover-implement-candidate",
    "discover-trainable-checkpoint",
    "discover-run",
    "discover-analyze",
    "discover-human-decision",
    "discover-select-candidate",
    "discover-promote",
]
LaunchKind = Literal["batch", "service", "resolver_only"]
OutputCheck = Literal[
    "evaluation_summary",
    "evaluation_episodes",
    "evaluation_node_sku_kpis",
    "evaluation_manifest",
    "dashboard_ready_artifacts",
    "baseline_evidence_pack",
    "baseline_score",
    "baseline_resolved_configs",
    "review_record",
    "discovery_score",
    "candidate_record",
    "resolved_config",
    "idea_index",
    "selector_decision",
    "context_pack",
    "task_packet",
    "candidate_workspace_summary",
    "implementation_handoff",
    "trainable_checkpoint_workflow",
    "checkpoint_candidate",
    "candidate_evidence_pack",
    "candidate_store",
    "journal",
    "experiment_tree",
    "run_summary",
    "throughput_summary",
    "analysis_summary",
    "analysis_reports",
    "analysis_evidence_pack",
    "solution_database",
    "human_decision_record",
    "resolver_selection_event",
    "champion_review",
    "champion_pr",
    "agent_trace",
]
DryRunStatus = Literal["not_run", "passed", "failed"]
ExecutionStatus = Literal["not_started", "running", "passed", "failed", "cancelled"]
PermissionState = Literal["preview_only", "approved", "denied"]
PreviewSeverity = Literal["info", "warning", "error"]
LeakScanStatus = Literal["not_required", "passed", "failed", "not_available"]

_DASHBOARD_REQUIRED_ARTIFACTS = (
    "summary.json",
    "episodes.parquet",
    "node_sku_kpis.parquet",
)
_PROMOTION_NUMBER_RE = re.compile(r"(?<![0-9A-Za-z._-])\d{4,}(?![0-9A-Za-z._-])")
_HIDDEN_PROMOTION_TOKEN_RE = re.compile(
    r"(?i)\S*(?:hidden_promotion|hidden-stress|hidden_stress|promotion_hidden|stress_hidden)\S*"
)


@dataclass(frozen=True)
class CommandMeta:
    """Typed UI launch metadata for one command kind."""

    command_kind: CommandKind
    requires_deep_agents: bool
    requires_langgraph_config: bool
    requires_agent_protocol_server: bool
    requires_agent_model_credentials: bool
    requires_candidate_harness: bool
    requires_promotion_redaction: bool
    agent_runtime: str | None
    agent_graph_id: str | None
    interactive_allowed: bool
    launch_kind: LaunchKind
    persistent_output_required: bool
    allow_blocked_supported: bool
    output_checks: tuple[OutputCheck, ...]

    def audit_payload(self) -> dict[str, Any]:
        """Return stable command metadata for audit records."""
        requires_agent_runtime = self.requires_deep_agents or self.requires_candidate_harness
        return {
            "requires_agent_runtime": requires_agent_runtime,
            "requires_deep_agents": self.requires_deep_agents,
            "requires_langgraph_config": self.requires_langgraph_config,
            "requires_agent_protocol_server": self.requires_agent_protocol_server,
            "requires_agent_model_credentials": self.requires_agent_model_credentials,
            "requires_candidate_harness": self.requires_candidate_harness,
            "requires_promotion_redaction": self.requires_promotion_redaction,
            "agent_runtime": self.agent_runtime,
            "agent_graph_id": self.agent_graph_id,
            "agent_trace": (
                "deep_agents/traces/*.jsonl" if "agent_trace" in self.output_checks else None
            ),
            "candidate_workspace_summary": (
                "deep_agents/runs/*_outputs.json"
                if "candidate_workspace_summary" in self.output_checks
                else None
            ),
            "interactive_allowed": self.interactive_allowed,
            "launch_kind": self.launch_kind,
            "persistent_output_required": self.persistent_output_required,
            "allow_blocked_supported": self.allow_blocked_supported,
            "output_checks": list(self.output_checks),
        }


@dataclass(frozen=True)
class HiddenSeedLookup:
    """Hidden promotion seed IDs plus evidence that lookup actually ran."""

    available: bool
    seed_ids: tuple[int, ...] = ()
    reason: str | None = None


_HIDDEN_SEED_LOOKUP_ERROR = "Cannot verify hidden promotion seed redaction"


COMMAND_META: dict[CommandKind, CommandMeta] = {
    "evaluate": CommandMeta(
        command_kind="evaluate",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=(
            "evaluation_summary",
            "evaluation_episodes",
            "evaluation_node_sku_kpis",
            "evaluation_manifest",
        ),
    ),
    "dashboard": CommandMeta(
        command_kind="dashboard",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="service",
        persistent_output_required=False,
        allow_blocked_supported=False,
        output_checks=("dashboard_ready_artifacts",),
    ),
    "discover-baseline": CommandMeta(
        command_kind="discover-baseline",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=(
            "baseline_evidence_pack",
            "baseline_score",
            "baseline_resolved_configs",
        ),
    ),
    "discover-evaluate": CommandMeta(
        command_kind="discover-evaluate",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=("discovery_score", "candidate_record", "resolved_config"),
    ),
    "discover-review": CommandMeta(
        command_kind="discover-review",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=("review_record",),
    ),
    "discover-suggest": CommandMeta(
        command_kind="discover-suggest",
        requires_deep_agents=True,
        requires_langgraph_config=True,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=True,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime="deep_agents",
        agent_graph_id="discovery_deep_agents_suggest",
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=("idea_index", "agent_trace"),
    ),
    "discover-plan-candidates": CommandMeta(
        command_kind="discover-plan-candidates",
        requires_deep_agents=True,
        requires_langgraph_config=True,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=True,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime="deep_agents",
        agent_graph_id="discovery_deep_agents_plan_candidates",
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=("selector_decision", "context_pack", "task_packet", "agent_trace"),
    ),
    "discover-implement-candidate": CommandMeta(
        command_kind="discover-implement-candidate",
        requires_deep_agents=True,
        requires_langgraph_config=True,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=True,
        requires_candidate_harness=True,
        requires_promotion_redaction=False,
        agent_runtime="deep_agents",
        agent_graph_id="discovery_deep_agents_implement_candidate",
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=(
            "candidate_workspace_summary",
            "implementation_handoff",
            "review_record",
            "discovery_score",
            "agent_trace",
        ),
    ),
    "discover-trainable-checkpoint": CommandMeta(
        command_kind="discover-trainable-checkpoint",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=(
            "trainable_checkpoint_workflow",
            "checkpoint_candidate",
            "discovery_score",
            "candidate_record",
            "candidate_store",
            "candidate_evidence_pack",
            "experiment_tree",
        ),
    ),
    "discover-run": CommandMeta(
        command_kind="discover-run",
        requires_deep_agents=True,
        requires_langgraph_config=True,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=True,
        requires_candidate_harness=True,
        requires_promotion_redaction=False,
        agent_runtime="deep_agents",
        agent_graph_id="discovery_deep_agents_loop",
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=(
            "candidate_store",
            "journal",
            "experiment_tree",
            "run_summary",
            "throughput_summary",
        ),
    ),
    "discover-analyze": CommandMeta(
        command_kind="discover-analyze",
        requires_deep_agents=True,
        requires_langgraph_config=True,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=True,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime="deep_agents",
        agent_graph_id="discovery_deep_agents_analyze",
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=(
            "analysis_summary",
            "analysis_reports",
            "analysis_evidence_pack",
            "solution_database",
            "agent_trace",
        ),
    ),
    "discover-human-decision": CommandMeta(
        command_kind="discover-human-decision",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=True,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=False,
        output_checks=("human_decision_record", "solution_database"),
    ),
    "discover-select-candidate": CommandMeta(
        command_kind="discover-select-candidate",
        requires_deep_agents=False,
        requires_langgraph_config=False,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=False,
        requires_candidate_harness=False,
        requires_promotion_redaction=False,
        agent_runtime=None,
        agent_graph_id=None,
        interactive_allowed=False,
        launch_kind="resolver_only",
        persistent_output_required=False,
        allow_blocked_supported=False,
        output_checks=("resolver_selection_event",),
    ),
    "discover-promote": CommandMeta(
        command_kind="discover-promote",
        requires_deep_agents=True,
        requires_langgraph_config=True,
        requires_agent_protocol_server=False,
        requires_agent_model_credentials=True,
        requires_candidate_harness=False,
        requires_promotion_redaction=True,
        agent_runtime="deep_agents",
        agent_graph_id="discovery_deep_agents_promote",
        interactive_allowed=False,
        launch_kind="batch",
        persistent_output_required=True,
        allow_blocked_supported=True,
        output_checks=("champion_review", "champion_pr", "agent_trace"),
    ),
}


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
class IdeaSelectionEvent:
    """Non-interactive UI idea-selection payload for plan-candidates previews.

    Launch-preview selection controls define the event shape and feed selected IDs into preview
    rendering. Persisting this payload belongs to the durable runner phase.
    """

    schema_version: Literal[1] = 1
    event_kind: Literal["ui_idea_selection"] = "ui_idea_selection"
    selection_event_id: str = ""
    run_dir: str = ""
    selected_idea_ids: tuple[str, ...] = ()
    selection_source: Literal["explicit_ui"] = "explicit_ui"
    interactive: Literal[False] = False
    actor: str = "local_user_or_service_identity"
    created_at: str = ""
    source_artifact_ids: tuple[str, ...] = ()
    rationale: str | None = None

    def audit_payload(self) -> dict[str, Any]:
        """Return a stable payload for future runner persistence."""
        return {
            "schema_version": self.schema_version,
            "event_kind": self.event_kind,
            "selection_event_id": self.selection_event_id,
            "run_dir": self.run_dir,
            "selected_idea_ids": list(self.selected_idea_ids),
            "selection_source": self.selection_source,
            "interactive": self.interactive,
            "actor": self.actor,
            "created_at": self.created_at,
            "source_artifact_ids": list(self.source_artifact_ids),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class LaunchPreview:
    """Preview-only command and audit metadata for a launch-capable workflow."""

    command_kind: CommandKind
    label: str
    command_preview: tuple[str, ...]
    replay_command: tuple[str, ...] = ()
    command_meta: CommandMeta | None = None
    launch_kind: LaunchKind = "batch"
    persistent_output_required: bool = True
    permission_state: PermissionState = "preview_only"
    dry_run_status: DryRunStatus = "not_run"
    execution_status: ExecutionStatus = "not_started"
    input_artifact_ids: tuple[str, ...] = ()
    config_snapshot_path: str | None = None
    config_snapshot_sha256: str | None = None
    output_root: str | None = None
    expected_outputs: tuple[str, ...] = ()
    service_endpoint: dict[str, Any] | None = None
    allow_blocked: bool = False
    redaction_applied: bool = False
    redaction_summary: dict[str, Any] = field(default_factory=dict)
    leak_scan_status: LeakScanStatus = "not_required"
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
        "lead_times": str(config.lead_time),
        "costs": str(config.cost),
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


def build_discover_baseline_preview(
    discovery_config_path: str | Path,
    *,
    output: str | Path,
    gate: str | None = None,
    baseline_policy_ref: str | Path | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-baseline`` without running rollouts."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-baseline",
        str(discovery_config_path),
        "--output",
        str(output),
    ]
    if gate is not None:
        command.extend(["--gate", gate])
    if baseline_policy_ref is not None:
        command.extend(["--baseline-policy-ref", str(baseline_policy_ref)])

    issues = list(validation.issues)
    if baseline_policy_ref is not None and not Path(baseline_policy_ref).exists():
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Baseline policy reference does not exist.",
                str(baseline_policy_ref),
                "baseline_policy_ref",
            )
        )
    _validate_discovery_output_path(validation, output, issues)
    return _launch_preview(
        command_kind="discover-baseline",
        label="Create Baseline Evidence",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(discovery_config_path),
            str(baseline_policy_ref) if baseline_policy_ref is not None else None,
        ),
        output_root=str(output),
        expected_outputs=(
            "baseline/baseline_evidence_pack.json",
            "baseline/score.json",
            "baseline/resolved_discovery_config.json",
            "baseline/resolved_experiment_config.json",
        ),
    )


def build_discover_evaluate_preview(
    discovery_config_path: str | Path,
    *,
    candidate: str,
    output: str | Path,
    gate: str | None = None,
    legacy_review_compatibility: bool = False,
    single_gate: bool = False,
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
    if legacy_review_compatibility:
        command.append("--legacy-review-compatibility")
    if single_gate:
        command.append("--single-gate")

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


def build_discover_review_preview(
    discovery_config_path: str | Path,
    *,
    candidate: str,
    output: str | Path,
    gate: str | None = None,
    task_packet_id: str | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-review`` without importing a candidate."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-review",
        str(discovery_config_path),
        "--candidate",
        candidate,
        "--output",
        str(output),
    ]
    if gate is not None:
        command.extend(["--gate", gate])
    if task_packet_id is not None:
        command.extend(["--task-packet-id", task_packet_id])

    issues = list(validation.issues)
    _validate_candidate_reference(candidate, issues)
    if task_packet_id is not None and not task_packet_id.strip():
        issues.append(LaunchPreviewIssue("error", "task_packet_id must not be empty."))
    _validate_discovery_output_path(validation, output, issues)
    return _launch_preview(
        command_kind="discover-review",
        label="Review Candidate",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(discovery_config_path),
            candidate,
            task_packet_id,
        ),
        output_root=str(_review_output_root(output)),
        expected_outputs=("reviews/*.json", "candidate metadata review artifacts"),
    )


def build_discover_suggest_preview(
    discovery_config_path: str | Path,
    *,
    output: str | Path,
    baseline_pack: str | Path | None = None,
    idea_budget: int | None = None,
    user_preference_tags: Sequence[str] | None = None,
    agent_workflow_config: str | Path | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-suggest`` without invoking the agent runtime."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-suggest",
        str(discovery_config_path),
        "--output",
        str(output),
    ]
    if baseline_pack is not None:
        command.extend(["--baseline-pack", str(baseline_pack)])
    if idea_budget is not None:
        command.extend(["--idea-budget", str(idea_budget)])
    for tag in user_preference_tags or ():
        command.extend(["--user-preference-tag", tag])
    if agent_workflow_config is not None:
        command.extend(["--agent-workflow-config", str(agent_workflow_config)])

    issues = list(validation.issues)
    _validate_optional_existing_file(baseline_pack, "baseline_pack", issues)
    _validate_optional_existing_file(agent_workflow_config, "agent_workflow_config", issues)
    if idea_budget is not None and idea_budget <= 0:
        issues.append(LaunchPreviewIssue("error", "idea_budget must be positive."))
    _validate_discovery_output_path(validation, output, issues)
    return _launch_preview(
        command_kind="discover-suggest",
        label="Suggest Ideas",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(discovery_config_path),
            str(baseline_pack) if baseline_pack is not None else None,
            str(agent_workflow_config) if agent_workflow_config is not None else None,
        ),
        output_root=str(output),
        expected_outputs=("ideas/index.jsonl", "ideas/*.json", "deep_agents/traces/*.jsonl"),
    )


def build_discover_plan_candidates_preview(
    discovery_config_path: str | Path,
    *,
    run_dir: str | Path,
    idea_ids: Sequence[str] | None = None,
    idea_budget: int | None = None,
    candidate_budget: int | None = None,
    combine: bool | None = None,
    interactive: bool = False,
    user_preference_tags: Sequence[str] | None = None,
    baseline_pack: str | Path | None = None,
    agent_workflow_config: str | Path | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-plan-candidates`` without invoking agents."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-plan-candidates",
        str(discovery_config_path),
        "--run-dir",
        str(run_dir),
    ]
    for idea_id in idea_ids or ():
        command.extend(["--idea-id", idea_id])
    if idea_budget is not None:
        command.extend(["--idea-budget", str(idea_budget)])
    if candidate_budget is not None:
        command.extend(["--candidate-budget", str(candidate_budget)])
    if combine is not None:
        command.append("--combine" if combine else "--no-combine")
    if interactive:
        command.append("--interactive")
    for tag in user_preference_tags or ():
        command.extend(["--user-preference-tag", tag])
    if baseline_pack is not None:
        command.extend(["--baseline-pack", str(baseline_pack)])
    if agent_workflow_config is not None:
        command.extend(["--agent-workflow-config", str(agent_workflow_config)])

    issues = list(validation.issues)
    _validate_existing_dir(run_dir, "run_dir", issues)
    _validate_optional_existing_file(baseline_pack, "baseline_pack", issues)
    _validate_optional_existing_file(agent_workflow_config, "agent_workflow_config", issues)
    _validate_nonempty_strings(idea_ids or (), "idea_id", issues)
    _validate_positive_optional_int(idea_budget, "idea_budget", issues)
    _validate_positive_optional_int(candidate_budget, "candidate_budget", issues)
    _validate_discovery_output_path(validation, run_dir, issues)
    return _launch_preview(
        command_kind="discover-plan-candidates",
        label="Plan Candidates",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=tuple(
            _input_ids(
                str(discovery_config_path),
                str(run_dir),
                str(baseline_pack) if baseline_pack is not None else None,
                str(agent_workflow_config) if agent_workflow_config is not None else None,
                *(idea_ids or ()),
            )
        ),
        output_root=str(run_dir),
        expected_outputs=(
            "selector/*.json",
            "context/context_pack.json",
            "task_packets/*.json",
            "deep_agents/traces/*.jsonl",
        ),
    )


def build_idea_selection_event(
    *,
    run_dir: str | Path,
    selected_idea_ids: Sequence[str],
    actor: str = "local_user_or_service_identity",
    selection_event_id: str | None = None,
    created_at: str | None = None,
    source_artifact_ids: Sequence[str] | None = None,
    rationale: str | None = None,
) -> IdeaSelectionEvent:
    """Build a non-persisted explicit UI idea-selection payload."""
    cleaned = tuple(str(idea_id).strip() for idea_id in selected_idea_ids if str(idea_id).strip())
    created = created_at or datetime.now(UTC).isoformat()
    stable_event_id = selection_event_id or (
        "ui_idea_selection_"
        + sha256(
            json.dumps(
                {
                    "run_dir": str(run_dir),
                    "selected_idea_ids": list(cleaned),
                    "created_at": created,
                    "actor": actor,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]
    )
    return IdeaSelectionEvent(
        selection_event_id=stable_event_id,
        run_dir=str(run_dir),
        selected_idea_ids=cleaned,
        actor=actor,
        created_at=created,
        source_artifact_ids=tuple(source_artifact_ids or ()),
        rationale=rationale,
    )


def build_discover_plan_candidates_preview_from_selection(
    discovery_config_path: str | Path,
    *,
    selection_event: IdeaSelectionEvent,
    idea_budget: int | None = None,
    candidate_budget: int | None = None,
    combine: bool | None = None,
    user_preference_tags: Sequence[str] | None = None,
    baseline_pack: str | Path | None = None,
    agent_workflow_config: str | Path | None = None,
) -> LaunchPreview:
    """Preview plan-candidates from an explicit non-interactive UI selection."""
    return build_discover_plan_candidates_preview(
        discovery_config_path,
        run_dir=selection_event.run_dir,
        idea_ids=selection_event.selected_idea_ids,
        idea_budget=idea_budget,
        candidate_budget=candidate_budget,
        combine=combine,
        interactive=False,
        user_preference_tags=user_preference_tags,
        baseline_pack=baseline_pack,
        agent_workflow_config=agent_workflow_config,
    )


def build_discover_implement_candidate_preview(
    discovery_config_path: str | Path,
    *,
    run_dir: str | Path,
    task_packet: str | Path,
    gate: str | None = None,
    legacy_review_compatibility: bool = False,
    single_gate: bool = False,
    agent_workflow_config: str | Path | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-implement-candidate`` without running the harness."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-implement-candidate",
        str(discovery_config_path),
        "--run-dir",
        str(run_dir),
        "--task-packet",
        str(task_packet),
    ]
    if gate is not None:
        command.extend(["--gate", gate])
    if legacy_review_compatibility:
        command.append("--legacy-review-compatibility")
    if single_gate:
        command.append("--single-gate")
    if agent_workflow_config is not None:
        command.extend(["--agent-workflow-config", str(agent_workflow_config)])

    issues = list(validation.issues)
    _validate_existing_dir(run_dir, "run_dir", issues)
    _validate_task_packet_ref(run_dir, task_packet, issues)
    _validate_optional_existing_file(agent_workflow_config, "agent_workflow_config", issues)
    _validate_discovery_output_path(validation, run_dir, issues)
    return _launch_preview(
        command_kind="discover-implement-candidate",
        label="Implement Candidate",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(discovery_config_path),
            str(run_dir),
            str(task_packet),
            str(agent_workflow_config) if agent_workflow_config is not None else None,
        ),
        output_root=str(run_dir),
        expected_outputs=(
            "implementation/*.json",
            "deep_agents/runs/*_outputs.json",
            "reviews/*.json",
            "evaluations/*/score.json",
        ),
    )


def build_discover_trainable_checkpoint_preview(
    discovery_config_path: str | Path,
    *,
    run_dir: str | Path,
    training_experiment: str | Path | None = None,
    stage: str | None = None,
    representation: str | None = None,
    gate: str | None = None,
    candidate_id: str | None = None,
    resume: bool | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-trainable-checkpoint`` without training."""
    validation = validate_discovery_config(discovery_config_path)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-trainable-checkpoint",
        str(discovery_config_path),
        "--run-dir",
        str(run_dir),
    ]
    if training_experiment is not None:
        command.extend(["--training-experiment", str(training_experiment)])
    if stage is not None:
        command.extend(["--stage", stage])
    if representation is not None:
        command.extend(["--representation", representation])
    if gate is not None:
        command.extend(["--gate", gate])
    if candidate_id is not None:
        command.extend(["--candidate-id", candidate_id])
    if resume is not None:
        command.append("--resume" if resume else "--no-resume")

    issues = list(validation.issues)
    _validate_discovery_output_path(validation, run_dir, issues)
    _validate_optional_repo_existing_file(
        training_experiment,
        "training_experiment",
        issues,
    )
    if stage is not None and not stage.strip():
        issues.append(LaunchPreviewIssue("error", "stage must not be empty."))
    if representation is not None and not representation.strip():
        issues.append(LaunchPreviewIssue("error", "representation must not be empty."))
    if candidate_id is not None and not candidate_id.strip():
        issues.append(LaunchPreviewIssue("error", "candidate_id must not be empty."))
    return _launch_preview(
        command_kind="discover-trainable-checkpoint",
        label="Run Trainable Checkpoint",
        command=command,
        validation=validation,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(discovery_config_path),
            str(training_experiment) if training_experiment is not None else None,
        ),
        output_root=str(run_dir),
        expected_outputs=(
            "trainable_checkpoints/*/workflow.json",
            "candidates/*/checkpoint_candidate.py",
            "evaluations/*/score.json",
            "evaluations/*/candidate_record.json",
            "candidate_store.json",
            "candidate_evidence/candidate_evidence_pack.json",
            "experiment_tree.json",
            "automated_review.json",
        ),
    )


def build_discover_run_preview(
    discovery_config_path: str | Path,
    *,
    output: str | Path,
    max_candidates: int | None = None,
    automation_level: str | None = None,
    wall_clock_budget_sec: float | None = None,
    gpu_hour_budget: float | None = None,
    batch_size: int | None = None,
    planning_interval: int | None = None,
    max_failure_rate: float | None = None,
    max_repeated_failures: int | None = None,
    max_no_improvement_batches: int | None = None,
    max_workers: int | None = None,
    gate: str | None = None,
    single_gate: bool = False,
    resume: bool | None = None,
    promotion_redaction: bool = False,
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
    ]
    if max_candidates is not None:
        command.extend(["--max-candidates", str(max_candidates)])
    if max_workers is not None:
        command.extend(["--max-workers", str(max_workers)])
    if resume is not None:
        command.append("--resume" if resume else "--no-resume")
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
    if single_gate:
        command.append("--single-gate")

    issues = list(validation.issues)
    if max_candidates is not None and max_candidates <= 0:
        issues.append(LaunchPreviewIssue("error", "max_candidates must be positive."))
    if max_workers is not None and max_workers <= 0:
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
        issues.append(LaunchPreviewIssue("error", "max_no_improvement_batches must be positive."))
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
        promotion_redaction=promotion_redaction,
        hidden_seed_lookup=(
            _hidden_promotion_seed_lookup_from_config(Path(discovery_config_path))
            if promotion_redaction
            else None
        ),
    )


def build_discover_analyze_preview(
    run_dir: str | Path,
    *,
    candidate_ids: Sequence[str] | None = None,
    all_evaluated: bool = False,
    human_notes: str | None = None,
    agent_workflow_config: str | Path | None = None,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-analyze`` without invoking agents."""
    run_path = Path(run_dir)
    command = ["uv", "run", "inventory-lab", "discover-analyze", str(run_path)]
    for candidate_id in candidate_ids or ():
        command.extend(["--candidate-id", candidate_id])
    if all_evaluated:
        command.append("--all-evaluated")
    if human_notes is not None:
        command.extend(["--human-note", human_notes])
    if agent_workflow_config is not None:
        command.extend(["--agent-workflow-config", str(agent_workflow_config)])

    issues: list[LaunchPreviewIssue] = []
    _validate_existing_dir(run_path, "run_dir", issues)
    _validate_nonempty_strings(candidate_ids or (), "candidate_id", issues)
    _validate_optional_existing_file(agent_workflow_config, "agent_workflow_config", issues)
    if human_notes is not None and not human_notes.strip():
        issues.append(LaunchPreviewIssue("error", "human_note must not be empty."))
    return _launch_preview(
        command_kind="discover-analyze",
        label="Analyze Candidates",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(run_path),
            str(agent_workflow_config) if agent_workflow_config is not None else None,
            *(candidate_ids or ()),
        ),
        output_root=str(run_path),
        expected_outputs=(
            "analysis_summary.json",
            "analysis/*/analysis_report.json",
            "analysis_evidence/analysis_evidence_pack.json",
            "solution_database.jsonl",
        ),
    )


def build_discover_human_decision_preview(
    run_dir: str | Path,
    *,
    candidate_node_id: str,
    decision: Literal["accepted", "rejected"],
    reviewer: str,
    rationale: str,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-human-decision`` without writing records."""
    run_path = Path(run_dir)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-human-decision",
        str(run_path),
        candidate_node_id,
        "--decision",
        decision,
        "--reviewer",
        reviewer,
        "--rationale",
        rationale,
    ]

    issues: list[LaunchPreviewIssue] = []
    _validate_existing_dir(run_path, "run_dir", issues)
    if decision not in {"accepted", "rejected"}:
        issues.append(LaunchPreviewIssue("error", "decision must be accepted or rejected."))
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
    if not reviewer.strip():
        issues.append(LaunchPreviewIssue("error", "reviewer must not be empty."))
    if not rationale.strip():
        issues.append(LaunchPreviewIssue("error", "rationale must not be empty."))
    return _launch_preview(
        command_kind="discover-human-decision",
        label="Record Human Decision",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=(str(run_path), candidate_node_id),
        output_root=str(run_path / "human_decisions"),
        expected_outputs=("human_decisions/*.json", "solution_database.jsonl"),
        hidden_seed_lookup=_hidden_promotion_seed_lookup_for_run(run_path),
    )


def build_discover_select_candidate_preview(
    run_dir: str | Path,
    *,
    eligibility: Literal["promotion-reviewed"] = "promotion-reviewed",
    output_format: Literal["json", "id"] = "json",
) -> LaunchPreview:
    """Preview resolver-backed candidate selection without treating stdout as truth."""
    run_path = Path(run_dir)
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-select-candidate",
        str(run_path),
        "--eligibility",
        eligibility,
        "--format",
        output_format,
    ]
    issues: list[LaunchPreviewIssue] = []
    _validate_existing_dir(run_path, "run_dir", issues)
    if eligibility != "promotion-reviewed":
        issues.append(
            LaunchPreviewIssue(
                "error",
                "eligibility must be promotion-reviewed for UI resolver selection.",
            )
        )
    if output_format not in {"json", "id"}:
        issues.append(LaunchPreviewIssue("error", "format must be json or id."))
    return _launch_preview(
        command_kind="discover-select-candidate",
        label="Resolve Promotion Candidate",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=(str(run_path),),
        output_root=None,
        expected_outputs=(),
    )


def build_discover_promote_preview(
    run_dir: str | Path,
    *,
    candidate_node_id: str,
    output: str | Path | None = None,
    validation_commands: Sequence[str] | None = None,
    risks: Sequence[str] | None = None,
    agent_workflow_config: str | Path | None = None,
    allow_blocked: bool = False,
) -> LaunchPreview:
    """Preview ``inventory-lab discover-promote`` without writing review artifacts."""
    run_path = Path(run_dir)
    sanitized_candidate_node_id = _promotion_candidate_node_id_for_preview(candidate_node_id)
    output_root = Path(output) if output is not None else run_path / sanitized_candidate_node_id
    command = [
        "uv",
        "run",
        "inventory-lab",
        "discover-promote",
        str(run_path),
        sanitized_candidate_node_id,
    ]
    if output is not None:
        command.extend(["--output", str(output)])
    for validation_command in validation_commands or ():
        command.extend(["--validation-command", validation_command])
    for risk in risks or ():
        command.extend(["--risk", risk])
    if agent_workflow_config is not None:
        command.extend(["--agent-workflow-config", str(agent_workflow_config)])
    if allow_blocked:
        command.append("--allow-blocked")

    issues: list[LaunchPreviewIssue] = []
    if not run_path.is_dir():
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Discovery run directory does not exist.",
                str(run_path),
            )
        )
    if candidate_node_id == "auto":
        issues.append(
            LaunchPreviewIssue(
                "error",
                "candidate_node_id='auto' is forbidden in UI promotion previews; "
                "use the resolver-backed selected node id.",
                field="candidate_node_id",
            )
        )
    elif not candidate_node_id.strip():
        issues.append(LaunchPreviewIssue("error", "candidate_node_id must not be empty."))
    elif run_path.is_dir() and not _candidate_node_exists(run_path, candidate_node_id):
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"Candidate node {candidate_node_id!r} was not found in candidate_store.json.",
                str(run_path / "candidate_store.json"),
            )
        )
    _validate_optional_existing_file(agent_workflow_config, "agent_workflow_config", issues)
    _validate_run_output_path(run_path, output_root, issues)
    _validate_nonempty_strings(validation_commands or (), "validation_command", issues)
    _validate_nonempty_strings(risks or (), "risk", issues)

    return _launch_preview(
        command_kind="discover-promote",
        label="Prepare Promotion Review",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=_input_ids(
            str(run_path),
            None if candidate_node_id == "auto" else candidate_node_id,
            str(agent_workflow_config) if agent_workflow_config is not None else None,
        ),
        output_root=str(output_root),
        expected_outputs=("champion_review.json", "champion_pr.md"),
        allow_blocked=allow_blocked,
        hidden_seed_lookup=_hidden_promotion_seed_lookup_for_run(run_path),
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
    if output_dir is None:
        issues.append(
            LaunchPreviewIssue(
                "error",
                "evaluate previews require --output-dir so the UI has a durable output root.",
                field="output_dir",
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
    if port > 65535:
        issues.append(LaunchPreviewIssue("error", "Dashboard port must be <= 65535."))

    return _launch_preview(
        command_kind="dashboard",
        label="Open KPI Dashboard",
        command=command,
        validation=None,
        issues=issues,
        input_artifact_ids=_input_ids(str(path), str(context_dir) if context_dir else None),
        output_root=None,
        expected_outputs=(),
        service_endpoint={
            "host": "127.0.0.1",
            "port": port,
            "url": f"http://127.0.0.1:{port}",
        },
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
    meta = preview.command_meta or command_meta_for(preview.command_kind)
    return {
        "schema_version": 1,
        "audit_id": stable_audit_id,
        "surface": "config_composer",
        "actor": actor,
        "requested_at": created_at,
        "permission_state": preview.permission_state,
        "command_kind": preview.command_kind,
        "command_preview": list(preview.command_preview),
        "replay_command": list(preview.replay_command or preview.command_preview),
        "command_meta": meta.audit_payload(),
        "launch_kind": preview.launch_kind,
        "interactive_allowed": meta.interactive_allowed,
        "persistent_output_required": preview.persistent_output_required,
        "allow_blocked": preview.allow_blocked,
        "allow_blocked_supported": meta.allow_blocked_supported,
        "service_endpoint": preview.service_endpoint,
        "redaction_applied": preview.redaction_applied,
        "redaction_summary": dict(preview.redaction_summary),
        "leak_scan_status": preview.leak_scan_status,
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
    service_endpoint: Mapping[str, Any] | None = None,
    allow_blocked: bool = False,
    hidden_seed_ids: Sequence[int] | None = None,
    hidden_seed_lookup: HiddenSeedLookup | None = None,
    promotion_redaction: bool = False,
) -> LaunchPreview:
    meta = command_meta_for(command_kind)
    rendered_issues = list(issues)
    _validate_interactive_policy(meta, command, rendered_issues)
    _validate_launch_kind_output_contract(meta, output_root, service_endpoint, rendered_issues)
    command_preview, redaction_applied, redaction_summary, leak_scan_status = (
        _render_preview_surfaces(
            command,
            meta=meta,
            hidden_seed_lookup=hidden_seed_lookup
            if hidden_seed_lookup is not None
            else _hidden_seed_lookup_from_ids(hidden_seed_ids),
            promotion_redaction=promotion_redaction,
            issues=rendered_issues,
        )
    )
    dry_run_status: DryRunStatus = (
        "failed" if any(issue.severity == "error" for issue in rendered_issues) else "passed"
    )
    snapshot_path = validation.config_path if validation is not None else None
    snapshot_sha = validation.snapshot_sha256 if validation is not None else None
    return LaunchPreview(
        command_kind=command_kind,
        label=label,
        command_preview=command_preview,
        replay_command=tuple(command),
        command_meta=meta,
        launch_kind=meta.launch_kind,
        persistent_output_required=meta.persistent_output_required,
        dry_run_status=dry_run_status,
        input_artifact_ids=tuple(input_artifact_ids),
        config_snapshot_path=snapshot_path,
        config_snapshot_sha256=snapshot_sha,
        output_root=output_root,
        expected_outputs=tuple(expected_outputs),
        service_endpoint=dict(service_endpoint) if service_endpoint is not None else None,
        allow_blocked=allow_blocked,
        redaction_applied=redaction_applied,
        redaction_summary=redaction_summary,
        leak_scan_status=leak_scan_status,
        validation=validation,
        issues=tuple(rendered_issues),
    )


def command_meta_for(command_kind: CommandKind) -> CommandMeta:
    """Return typed launch metadata for one command kind."""
    return COMMAND_META[command_kind]


def _validate_interactive_policy(
    meta: CommandMeta,
    command: Sequence[str],
    issues: list[LaunchPreviewIssue],
) -> None:
    if meta.interactive_allowed:
        return
    if any(arg == "--interactive" for arg in command):
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"{meta.command_kind} is not allowed to render terminal interactive mode.",
                field="interactive_allowed",
            )
        )


def _validate_launch_kind_output_contract(
    meta: CommandMeta,
    output_root: str | None,
    service_endpoint: Mapping[str, Any] | None,
    issues: list[LaunchPreviewIssue],
) -> None:
    if meta.launch_kind == "batch" and meta.persistent_output_required and not output_root:
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Batch launch previews require a durable output root.",
                field="output_root",
            )
        )
    if meta.launch_kind == "service" and service_endpoint is None:
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Service launch previews require a service_endpoint.",
                field="service_endpoint",
            )
        )
    if meta.launch_kind == "resolver_only" and output_root is not None:
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Resolver-only previews must not declare an artifact output root.",
                field="output_root",
            )
        )


def _render_preview_surfaces(
    command: Sequence[str],
    *,
    meta: CommandMeta,
    hidden_seed_lookup: HiddenSeedLookup,
    promotion_redaction: bool,
    issues: list[LaunchPreviewIssue],
) -> tuple[tuple[str, ...], bool, dict[str, Any], LeakScanStatus]:
    if not meta.requires_promotion_redaction and not promotion_redaction:
        return (
            tuple(command),
            False,
            {"redactor": "not_required", "hidden_seed_ids_checked": False},
            "not_required",
        )

    redacted, changed = redact_for_ui(list(command), promotion_context=True)
    rendered = tuple(str(item) for item in redacted)
    summary: dict[str, Any] = {
        "redactor": "redact_for_ui",
        "promotion_context": True,
        "changed": changed,
        "hidden_seed_ids_checked": hidden_seed_lookup.available
        and bool(hidden_seed_lookup.seed_ids),
        "hidden_seed_lookup_available": hidden_seed_lookup.available,
        "hidden_seed_lookup_reason": hidden_seed_lookup.reason,
        "leaked_seed_ids": [],
    }
    if not hidden_seed_lookup.available or not hidden_seed_lookup.seed_ids:
        issues.append(
            LaunchPreviewIssue(
                "error",
                hidden_seed_lookup.reason or "Cannot verify hidden promotion seed redaction.",
                field="leak_scan_status",
            )
        )
        return rendered, changed, summary, "not_available"

    leaked = _hidden_seed_leaks_in_rendered(rendered, hidden_seed_lookup.seed_ids)
    summary["leaked_seed_ids"] = leaked
    if leaked:
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"Display command preview leaked hidden promotion seed IDs: {leaked}.",
                field="command_preview",
            )
        )
        return rendered, changed, summary, "failed"
    return rendered, changed, summary, "passed"


def _hidden_seed_leaks_in_rendered(
    rendered: Sequence[str],
    hidden_seed_ids: Sequence[int],
) -> list[int]:
    structured_leaks = set(find_seed_id_leaks(list(rendered), hidden_seed_ids))
    joined = "\n".join(rendered)
    substring_leaks = {int(seed) for seed in hidden_seed_ids if str(int(seed)) in joined}
    return sorted(structured_leaks | substring_leaks)


def redact_for_ui(value: Any, *, promotion_context: bool = False) -> tuple[Any, bool]:
    """Redact held-out promotion seed details from arbitrary UI payloads."""

    def walk(item: Any, in_promotion: bool) -> tuple[Any, bool]:
        if isinstance(item, Mapping):
            local_promotion = in_promotion or _mapping_is_promotion(item)
            changed = False
            redacted: dict[Any, Any] = {}
            for key, nested in item.items():
                key_text = str(key).lower()
                if local_promotion and _is_sensitive_promotion_key(key_text):
                    redacted[key] = "<hidden>"
                    changed = True
                    continue
                child, child_changed = walk(nested, local_promotion)
                redacted[key] = child
                changed = changed or child_changed
            return redacted, changed
        if isinstance(item, list):
            changed = False
            values: list[Any] = []
            for nested in item:
                child, child_changed = walk(nested, in_promotion)
                values.append(child)
                changed = changed or child_changed
            return values, changed
        if isinstance(item, tuple):
            changed = False
            values = []
            for nested in item:
                child, child_changed = walk(nested, in_promotion)
                values.append(child)
                changed = changed or child_changed
            return tuple(values), changed
        if isinstance(item, str) and in_promotion:
            redacted = _redact_promotion_string(item)
            return redacted, redacted != item
        return item, False

    return walk(value, promotion_context)


def _mapping_is_promotion(item: Mapping[Any, Any]) -> bool:
    split = str(item.get("seed_split") or item.get("split") or "").lower()
    if split == "promotion":
        return True
    visible = item.get("candidate_visible")
    name = str(item.get("name") or item.get("seed_bundle") or "").lower()
    return visible is False and "promotion" in name


def _is_sensitive_promotion_key(key: str) -> bool:
    if key in {"seed_split", "common_random_numbers", "candidate_visible"}:
        return False
    return "seed" in key or "stress" in key or key in {"scenario_path", "scenario_paths"}


def _redact_promotion_string(value: str) -> str:
    redacted = _HIDDEN_PROMOTION_TOKEN_RE.sub("<hidden>", value)
    return _PROMOTION_NUMBER_RE.sub("<hidden-seed-id>", redacted)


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


def _validate_existing_dir(
    value: str | Path,
    field: str,
    issues: list[LaunchPreviewIssue],
) -> None:
    path = Path(value)
    if not path.is_dir():
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"{field} directory does not exist.",
                str(path),
                field,
            )
        )


def _validate_optional_existing_file(
    value: str | Path | None,
    field: str,
    issues: list[LaunchPreviewIssue],
) -> None:
    if value is None:
        return
    path = Path(value)
    if not path.exists() or not path.is_file():
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"{field} file does not exist.",
                str(path),
                field,
            )
        )


def _validate_optional_repo_existing_file(
    value: str | Path | None,
    field: str,
    issues: list[LaunchPreviewIssue],
) -> None:
    if value is None:
        return
    resolved = _resolve_repo_relative_file(Path(value))
    if resolved is None:
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"{field} file does not exist.",
                str(value),
                field,
            )
        )
        return
    try:
        with resolved.open("rb"):
            pass
    except OSError as exc:
        issues.append(
            LaunchPreviewIssue(
                "error",
                f"{field} file is not readable: {exc}",
                str(resolved),
                field,
            )
        )


def _resolve_repo_relative_file(path: Path) -> Path | None:
    candidates = [path]
    if not path.is_absolute():
        repo_root = find_repo_root(Path(__file__))
        candidates.append(repo_root / path)
    for candidate in dict.fromkeys(candidates):
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _validate_nonempty_strings(
    values: Sequence[str],
    field: str,
    issues: list[LaunchPreviewIssue],
) -> None:
    if any(not value.strip() for value in values):
        issues.append(
            LaunchPreviewIssue("error", f"{field} values must not be empty.", field=field)
        )


def _validate_positive_optional_int(
    value: int | None,
    field: str,
    issues: list[LaunchPreviewIssue],
) -> None:
    if value is not None and value <= 0:
        issues.append(LaunchPreviewIssue("error", f"{field} must be positive.", field=field))


def _validate_task_packet_ref(
    run_dir: str | Path,
    task_packet: str | Path,
    issues: list[LaunchPreviewIssue],
) -> None:
    raw = Path(task_packet)
    if not str(task_packet).strip():
        issues.append(LaunchPreviewIssue("error", "task_packet must not be empty."))
        return
    if raw.is_absolute():
        if raw.exists() and raw.is_file():
            try:
                raw.resolve().relative_to(Path(run_dir).resolve())
            except ValueError:
                issues.append(
                    LaunchPreviewIssue(
                        "error",
                        "task_packet path must live under run_dir.",
                        str(raw),
                        "task_packet",
                    )
                )
            return
        issues.append(
            LaunchPreviewIssue("error", "task_packet file does not exist.", str(raw), "task_packet")
        )
        return

    base = Path(run_dir)
    candidates = [
        base / raw,
        base / "task_packets" / raw,
        base / "task_packets" / f"{raw}.json",
    ]
    if not any(candidate.exists() and candidate.is_file() for candidate in candidates):
        issues.append(
            LaunchPreviewIssue(
                "error",
                "task_packet must resolve to a task packet JSON file under run_dir.",
                str(task_packet),
                "task_packet",
            )
        )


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


def _validate_run_output_path(
    run_dir: Path,
    output: str | Path,
    issues: list[LaunchPreviewIssue],
) -> None:
    if not run_dir.exists():
        return
    if not _is_relative_to(Path(output), run_dir):
        issues.append(
            LaunchPreviewIssue(
                "error",
                "Output path must stay under the selected discovery run directory.",
                str(output),
                "output",
            )
        )


def _is_relative_to(path: Path, root: Path) -> bool:
    path_resolved = path.resolve(strict=False)
    root_resolved = root.resolve(strict=False)
    return path_resolved == root_resolved or root_resolved in path_resolved.parents


def _review_output_root(output: str | Path) -> Path:
    path = Path(output)
    return path.with_suffix("") if path.suffix == ".json" else path


def _promotion_candidate_node_id_for_preview(candidate_node_id: str) -> str:
    if candidate_node_id == "auto":
        return "<resolver-required-candidate-node-id>"
    return candidate_node_id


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


def _hidden_seed_lookup_from_ids(seed_ids: Sequence[int] | None) -> HiddenSeedLookup:
    if seed_ids is None:
        return _hidden_seed_lookup_unavailable("seed lookup did not run")
    normalized = tuple(int(seed) for seed in seed_ids)
    if not normalized:
        return _hidden_seed_lookup_unavailable("seed lookup returned no seed IDs")
    return HiddenSeedLookup(available=True, seed_ids=normalized)


def _hidden_seed_lookup_unavailable(reason: str) -> HiddenSeedLookup:
    return HiddenSeedLookup(
        available=False,
        reason=f"{_HIDDEN_SEED_LOOKUP_ERROR}: {reason}.",
    )


def _hidden_promotion_seed_lookup_for_run(run_dir: Path) -> HiddenSeedLookup:
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return _hidden_seed_lookup_unavailable(f"{summary_path} is missing")
    try:
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _hidden_seed_lookup_unavailable(f"{summary_path} is unreadable")
    if not isinstance(raw, Mapping):
        return _hidden_seed_lookup_unavailable(f"{summary_path} is malformed")
    config_value = raw.get("discovery_config") or raw.get("discovery_config_path")
    if not isinstance(config_value, str) or not config_value.strip():
        return _hidden_seed_lookup_unavailable("run_summary.json has no discovery_config path")
    config_path = Path(config_value)
    if not config_path.exists():
        fallback = run_dir / config_path
        if fallback.exists():
            config_path = fallback
    if not config_path.exists():
        return _hidden_seed_lookup_unavailable(f"discovery config {config_path} is missing")
    return _hidden_promotion_seed_lookup_from_config(config_path)


def _hidden_promotion_seed_lookup_from_config(config_path: Path) -> HiddenSeedLookup:
    raw = _load_yaml_mapping(config_path, [])
    if raw is None:
        return _hidden_seed_lookup_unavailable(f"{config_path} is unreadable")
    seeds = raw.get("seeds")
    if not isinstance(seeds, Mapping):
        return _hidden_seed_lookup_unavailable(f"{config_path} has no seeds mapping")
    promotion_value = seeds.get("promotion")
    if not isinstance(promotion_value, str) or not promotion_value.strip():
        return _hidden_seed_lookup_unavailable(f"{config_path} has no promotion seed bundle")
    promotion_path = Path(promotion_value)
    if not promotion_path.exists():
        fallback = config_path.parent / promotion_path
        if fallback.exists():
            promotion_path = fallback
    if not promotion_path.exists():
        return _hidden_seed_lookup_unavailable(f"promotion seed bundle {promotion_path} is missing")
    try:
        bundle = yaml.safe_load(promotion_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return _hidden_seed_lookup_unavailable(
            f"promotion seed bundle {promotion_path} is unreadable"
        )
    if not isinstance(bundle, Mapping) or not isinstance(bundle.get("seed_ids"), list):
        return _hidden_seed_lookup_unavailable(
            f"promotion seed bundle {promotion_path} has no seed_ids list"
        )
    seed_ids = tuple(int(seed) for seed in bundle["seed_ids"])
    if not seed_ids:
        return _hidden_seed_lookup_unavailable(f"promotion seed bundle {promotion_path} is empty")
    return HiddenSeedLookup(available=True, seed_ids=seed_ids)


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
    "COMMAND_META",
    "CommandKind",
    "CommandMeta",
    "ConfigValidationPreview",
    "DryRunStatus",
    "ExecutionStatus",
    "IdeaSelectionEvent",
    "LaunchKind",
    "LaunchPreview",
    "LaunchPreviewIssue",
    "OutputCheck",
    "PermissionState",
    "build_dashboard_preview",
    "build_discover_analyze_preview",
    "build_discover_baseline_preview",
    "build_discover_evaluate_preview",
    "build_discover_human_decision_preview",
    "build_discover_implement_candidate_preview",
    "build_discover_plan_candidates_preview",
    "build_discover_plan_candidates_preview_from_selection",
    "build_discover_promote_preview",
    "build_discover_review_preview",
    "build_discover_run_preview",
    "build_discover_select_candidate_preview",
    "build_discover_suggest_preview",
    "build_discover_trainable_checkpoint_preview",
    "build_evaluate_preview",
    "build_idea_selection_event",
    "build_launch_audit_record",
    "command_meta_for",
    "redact_for_ui",
    "validate_discovery_config",
    "validate_experiment_config",
    "write_launch_audit_record",
]
